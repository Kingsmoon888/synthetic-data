"""
Try non-linear version of our model, which offers greater modeling flexibility and enhanced predictive capability for complex ionic transport phenomena.

Example::

    from ours_nonlinear import ours_nonlinear_mape, ours_nonlinearMAPERegressor

    ours_nonlinear_result = ours_nonlinear_mape(
        data_samples=data_samples, index=i, L=labeled_num, U=unlabeled_num,
        random_index_smote=random_index_smote[i][:sweep_num],
        random_index=random_index[i],
        estimator=ours_nonlinearMAPERegressor(prediction_branch="average"),
    )
"""
from collections import namedtuple
from itertools import product
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

__all__ = ['ours_nonlinearMAPERegressor', 'ours_nonlinear_mape']

EPSILON = 1e-12
KERNELS = ('add_rbf', 'add_matern32', 'add_rbf2')
ModelConfig = namedtuple('ModelConfig', [
    'kernel', 'target_transform', 'bandwidth', 'partial_features', 'ridge',
    'consistency', 'full_weight'])
EnsembleConfig = namedtuple('EnsembleConfig', ['ensemble_size', 'calibrate'])


def _check_x(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] < 1 or not np.all(np.isfinite(values)):
        raise ValueError("X must be a finite two-dimensional feature array")
    return values


def _scale(values):
    scale = np.std(values, axis=0, ddof=1)
    return np.where(np.isfinite(scale) & (scale > EPSILON), scale, 1.0)


def _partial_order(x_values, target, count):
    residual = target.copy()
    selected = []
    gram = np.dot(x_values.T, x_values) / len(target)
    rhs = np.dot(x_values.T, target) / len(target)
    for unused in range(count):
        scores = np.abs(np.dot(x_values.T, residual))
        if selected:
            scores[selected] = -np.inf
        selected.append(int(np.argmax(scores)))
        matrix = gram[np.ix_(selected, selected)] + 0.01 * np.eye(len(selected))
        beta = cho_solve(cho_factor(matrix, check_finite=False),
                         rhs[selected], check_finite=False)
        residual = target - np.dot(x_values[:, selected], beta)
    return np.asarray(selected, dtype=int)


def _prepare_blocks(full, partial, synthetic_full, synthetic_partial):
    p, k = full.shape[1], partial.shape[1]
    supervised = np.zeros((p + k, p + k))
    supervised[:p, :p] = np.dot(full.T, full) / len(full)
    supervised[p:, p:] = np.dot(partial.T, partial) / len(partial)
    difference = np.hstack((synthetic_full, -synthetic_partial))
    consistency = np.dot(difference.T, difference) / len(difference)
    return supervised, consistency


def _solve_blocks(supervised, consistency_gram, rhs, ridge, consistency, full_width):
    matrix = supervised + consistency * consistency_gram
    matrix = matrix.copy()
    matrix.flat[::len(matrix) + 1] += ridge
    coefficients = cho_solve(cho_factor(matrix, check_finite=False), rhs,
                             check_finite=False)
    return coefficients[:full_width], coefficients[full_width:]


def _representatives(X):
    centered = X - X.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    active = np.flatnonzero(norms > 1e-12)
    selected = []
    for j in active:
        if not selected or np.max(np.abs(centered[:, selected].T @ centered[:, j]) /
                                  (norms[selected] * norms[j])) < 1 - 1e-10:
            selected.append(int(j))
    return np.asarray(selected if selected else [0], dtype=int)


def _raw_kernel(X, centers, bandwidth, kernel):
    squared = (X[:, None, :] - centers[None, :, :]) ** 2 / float(bandwidth) ** 2
    if kernel in ('add_rbf', 'add_rbf2'):
        values = np.exp(-0.5 * squared).mean(axis=2)
        return values ** 2 if kernel == 'add_rbf2' else values
    if kernel == 'add_matern32':
        radius = np.sqrt(3 * squared)
        return ((1 + radius) * np.exp(-radius)).mean(axis=2)
    raise ValueError('Unknown additive kernel: %s' % kernel)


def _fit_additive(X, bandwidth, kernel):
    selected = _representatives(X)
    centers = X[:, selected].copy()
    raw = _raw_kernel(centers, centers, bandwidth, kernel)
    column_mean, grand_mean = raw.mean(axis=0), float(raw.mean())
    centered = raw - column_mean[None, :] - column_mean[:, None] + grand_mean
    centered = (centered + centered.T) / 2
    values, vectors = np.linalg.eigh(centered)
    keep = values > max(1e-12, values.max() * 1e-10)
    energy = float(values[keep].sum() / len(X))
    projection = (vectors[:, keep] / np.sqrt(values[keep])[None, :] / np.sqrt(energy)
                  if energy > 1e-12 else np.zeros((len(X), 1)))
    state = dict(selected=selected, centers=centers, bandwidth=bandwidth, kernel=kernel,
                 column_mean=column_mean, grand_mean=grand_mean, projection=projection)
    return centered @ projection, state


def _transform_additive(X, state):
    raw = _raw_kernel(X[:, state['selected']], state['centers'], state['bandwidth'], state['kernel'])
    centered = raw - raw.mean(axis=1)[:, None] - state['column_mean'][None, :] + state['grand_mean']
    return centered @ state['projection']


def mape_calibration_scale(y_values, predictions):
    """Return the positive scalar minimizing sum(abs(y - scalar*p) / y).

    The lower weighted median is used when the minimizer is an interval.
    Dividing weights by their maximum preserves the optimum and avoids a
    large weighted sum. Inputs must be finite and strictly positive.
    """
    actual = np.asarray(y_values, dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    if actual.ndim != 1 or predicted.shape != actual.shape or not len(actual):
        raise ValueError("Calibration requires equally sized, nonempty vectors")
    if (not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted))
            or np.any(actual <= 0) or np.any(predicted <= 0)):
        raise ValueError("Calibration requires finite, strictly positive values")
    ratios = actual / predicted
    weights = predicted / actual
    if not np.all(np.isfinite(ratios)) or not np.all(np.isfinite(weights)):
        raise FloatingPointError("Calibration ratios exceed floating-point range")
    order = np.argsort(ratios, kind="mergesort")
    ordered_weights = weights[order] / np.max(weights)
    cumulative = np.cumsum(ordered_weights)
    position = int(np.searchsorted(cumulative, 0.5 * cumulative[-1], side="left"))
    return float(ratios[order[min(position, len(order) - 1)]])


def _mape_percent(actual, predicted):
    return 100.0 * float(np.mean(np.abs(actual - predicted) / actual))


def _array_hash(values):
    values = np.ascontiguousarray(values, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


class _RegressionCore:
    """Shared validated grids, fold-local transforms and coupled linear solve."""

    def __init__(self, bandwidths=(0.3, 1.0, 3.0), partial_feature_counts=(2, 4, 8),
                 ridges=(0.001, 0.01, 0.1, 1.0), consistencies=(0.01, 0.1, 1.0),
                 target_transforms=('raw', 'log'), full_weights=(0.5, 1.0),
                 cv=5, synthetic_count=200, feature_clip=5.0, random_state=0):
        self.bandwidths = tuple(bandwidths)
        self.partial_feature_counts = tuple(partial_feature_counts)
        self.ridges = tuple(ridges)
        self.consistencies = tuple(consistencies)
        self.target_transforms = tuple(target_transforms)
        self.full_weights = tuple(full_weights)
        self.cv = cv
        self.synthetic_count = synthetic_count
        self.feature_clip = feature_clip
        self.random_state = random_state

    def _validate(self, rows, features):
        if rows < 4:
            raise ValueError("Kernel two-view requires at least four training rows")
        for name, values, positive in (("bandwidths", self.bandwidths, True),
                                      ("ridges", self.ridges, True),
                                      ("consistencies", self.consistencies, False)):
            if not values or not np.all(np.isfinite(values)) or min(values) < 0 or (positive and min(values) == 0):
                raise ValueError("Invalid {} grid".format(name))
            if len(set(values)) != len(values):
                raise ValueError("{} cannot contain duplicates".format(name))
        if not self.partial_feature_counts or any(int(v) != v or v < 1 for v in self.partial_feature_counts):
            raise ValueError("partial_feature_counts must contain positive integers")
        self._counts = tuple(sorted(set(min(int(v), features) for v in self.partial_feature_counts)))
        if not self.target_transforms or any(t not in ("raw", "log") for t in self.target_transforms) or len(set(self.target_transforms)) != len(self.target_transforms):
            raise ValueError("target_transforms must contain unique raw/log entries")
        if not self.full_weights or not np.all(np.isfinite(self.full_weights)) or min(self.full_weights) < 0 or max(self.full_weights) > 1 or len(set(self.full_weights)) != len(self.full_weights):
            raise ValueError("full_weights must be unique finite numbers in [0, 1]")
        if int(self.cv) != self.cv or not 2 <= self.cv <= rows:
            raise ValueError("cv must be an integer in [2, n_samples]")
        if int(self.synthetic_count) != self.synthetic_count or self.synthetic_count < 1:
            raise ValueError("synthetic_count must be a positive integer")
        if self.feature_clip is not None and (not np.isfinite(self.feature_clip) or self.feature_clip <= 0):
            raise ValueError("feature_clip must be positive and finite or None")
        if not isinstance(self.random_state, (int, np.integer)) or not 0 <= self.random_state < 2 ** 32:
            raise ValueError("random_state must be an integer in [0, 2**32)")

    def _transform_x(self, values, state):
        normalized = (values - state["x_center"]) / state["x_scale"]
        if self.feature_clip is not None:
            normalized = np.clip(normalized, -self.feature_clip, self.feature_clip)
        return normalized - state["clip_center"]

    @staticmethod
    def _prepare_y(values, transform):
        transformed = np.log(values) if transform == "log" else values.copy()
        center, scale = float(np.mean(transformed)), float(_scale(transformed))
        return (transformed - center) / scale, center, scale

    @staticmethod
    def _inverse_y(prediction, transform):
        if transform == "log":
            return np.exp(np.clip(prediction, -700.0, 700.0))
        return np.maximum(prediction, EPSILON)


class _SyntheticPreparation:
    """Reuse fixed raw rows while learning transformations on real train only."""

    def _configure_synthetic(self, feature_names, synthetic_use_count,
                             synthetic_indices, synthetic_X=None,
                             preparation_events=None, scope='ensemble_refit'):
        self.feature_names = None if feature_names is None else tuple(feature_names)
        self.synthetic_use_count = synthetic_use_count
        self.synthetic_indices = None if synthetic_indices is None else tuple(synthetic_indices)
        self._synthetic_pool = synthetic_X
        self._preparation_events = [] if preparation_events is None else preparation_events
        self._pool_scope = scope

    def _validate_synthetic(self, feature_count):
        if (isinstance(self.synthetic_count, (bool, np.bool_))
                or not isinstance(self.synthetic_count, (int, np.integer))
                or isinstance(self.synthetic_use_count, (bool, np.bool_))
                or not isinstance(self.synthetic_use_count, (int, np.integer))
                or not 1 <= self.synthetic_use_count <= self.synthetic_count):
            raise ValueError('Require integer counts with 1 <= synthetic_use_count <= synthetic_count')
        if self._synthetic_pool is None:
            raise ValueError('synthetic_X is required; read the existing synthetic CSV before fit')
        if self._synthetic_pool.shape != (self.synthetic_count, feature_count):
            raise ValueError('synthetic_X must have synthetic_count rows and match X feature columns')
        indices = (tuple(range(self.synthetic_use_count)) if self.synthetic_indices is None
                   else self.synthetic_indices)
        if (len(indices) != self.synthetic_use_count or len(set(indices)) != len(indices)
                or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                       or not 0 <= i < self.synthetic_count for i in indices)):
            raise ValueError('synthetic_indices must contain synthetic_use_count unique valid positions')
        columns = (tuple('x%d' % i for i in range(feature_count)) if self.feature_names is None
                   else self.feature_names)
        if len(columns) != feature_count or len(set(columns)) != feature_count:
            raise ValueError('feature_names must match the unique X columns')
        return np.asarray(indices, dtype=int), columns

    def _prepare_x(self, values, random_state):
        values = _check_x(values)
        indices, columns = self._validate_synthetic(values.shape[1])
        raw_pool = self._synthetic_pool
        state = dict(x_center=np.mean(values, axis=0), x_scale=_scale(values),
                     clip_center=np.zeros(values.shape[1]))
        normalized = self._transform_x(values, state)
        state['clip_center'] = np.mean(normalized, axis=0)
        normalized -= state['clip_center']
        selected_raw = raw_pool[indices]
        synthetic = self._transform_x(selected_raw, state)
        agreement_pool = np.vstack((normalized, synthetic))
        pool_center = np.mean(agreement_pool, axis=0)
        agreement_pool -= pool_center
        raw_hash = _array_hash(values)
        self._preparation_events.append(dict(
            scope=self._pool_scope, raw_training_sha256=raw_hash,
            real_training_count=int(len(values)), used_count=int(len(indices)),
            consistency_pool_count=int(len(agreement_pool)),
            selected_indices=indices.tolist(), columns=list(columns),
            pool_source='fixed_external_features', pool_count=int(len(raw_pool)),
            pool_sha256=_array_hash(raw_pool), selected_raw_sha256=_array_hash(selected_raw),
            normalized_train_sha256=_array_hash(normalized),
            transformed_selected_synthetic_sha256=_array_hash(synthetic),
            centered_agreement_sha256=_array_hash(agreement_pool),
            candidate_cv_seed=int(self.random_state), local_cv_seed=int(random_state),
            preprocessing=dict(x_center=state['x_center'].tolist(),
                               x_scale=state['x_scale'].tolist(),
                               clip_center=state['clip_center'].tolist(),
                               agreement_pool_center=pool_center.tolist())))
        self.synthetic_raw_X_ = raw_pool.copy()
        self.synthetic_selected_X_ = selected_raw.copy()
        self.selected_synthetic_indices_ = indices.copy()
        self._last_train_hash = raw_hash
        return normalized, agreement_pool, state


class _AdditiveCandidates(_SyntheticPreparation, _RegressionCore):
    """OOF candidates conditional on a fixed external synthetic feature pool."""

    def __init__(self, kernels=KERNELS, synthetic_X=None, feature_names=None,
                 synthetic_use_count=50, synthetic_indices=None,
                 preparation_events=None, scope='candidate', **kwargs):
        _RegressionCore.__init__(self, **kwargs)
        self.kernels = tuple(kernels)
        self._configure_synthetic(feature_names, synthetic_use_count,
                                  synthetic_indices, synthetic_X,
                                  preparation_events, scope)

    def _configs(self):
        return [ModelConfig(*values) for values in product(
            self.kernels, self.target_transforms, self.bandwidths, self._counts,
            self.ridges, self.consistencies, self.full_weights)]

    def fit(self, X, y):
        X, y = _check_x(X), np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(X) or np.any(y <= 0) or not np.all(np.isfinite(y)):
            raise ValueError('Require matching positive finite targets')
        self._validate(len(y), X.shape[1])
        if not self.kernels or any(k not in KERNELS for k in self.kernels):
            raise ValueError('Invalid additive kernel grid')
        configs = self._configs()
        positions = {c: i for i, c in enumerate(configs)}
        prediction = np.empty((len(configs), len(y)))
        folds = np.array_split(np.random.RandomState(self.random_state).permutation(len(y)), self.cv)
        self.cv_fold_indices_ = []
        self.cv_geometry_indices_ = []
        for fold, validation in enumerate(folds):
            train = np.setdiff1d(np.arange(len(y)), validation)
            self.cv_fold_indices_.append((train.copy(), validation.copy()))
            normalized, synthetic, state = self._prepare_x(X[train], self.random_state + fold + 1)
            validation_x = self._transform_x(X[validation], state)
            target_cache = {}
            for transform in self.target_transforms:
                t, center, scale = self._prepare_y(y[train], transform)
                target_cache[transform] = (t, center, scale, _partial_order(normalized, t, max(self._counts)))
            self.cv_geometry_indices_.append(_representatives(normalized).tolist())
            for kernel, bandwidth in product(self.kernels, self.bandwidths):
                full, kernel_state = _fit_additive(normalized, bandwidth, kernel)
                full_u = _transform_additive(synthetic, kernel_state)
                full_v = _transform_additive(validation_x, kernel_state)
                for transform, count in product(self.target_transforms, self._counts):
                    t, center, scale, order = target_cache[transform]
                    selected = order[:count]
                    supervised, agreement = _prepare_blocks(full, normalized[:, selected], full_u, synthetic[:, selected])
                    rhs = np.r_[full.T @ t, normalized[:, selected].T @ t] / len(train)
                    for ridge, gamma in product(self.ridges, self.consistencies):
                        a, b = _solve_blocks(supervised, agreement, rhs, ridge, gamma, full.shape[1])
                        f, g = full_v @ a, validation_x[:, selected] @ b
                        for weight in self.full_weights:
                            config = ModelConfig(kernel, transform, bandwidth, count, ridge, gamma, weight)
                            prediction[positions[config], validation] = self._inverse_y(
                                center + scale * (weight * f + (1 - weight) * g), transform)
        errors = 100 * np.abs(prediction - y[None, :]) / y[None, :]
        scores = errors.mean(axis=1)
        scores[~np.isfinite(scores)] = np.inf
        if not np.any(np.isfinite(scores)):
            raise FloatingPointError('All additive candidates failed')
        self.cv_predictions_ = prediction
        self.cv_results_ = dict(params=[c._asdict() for c in configs], mape_percent=scores,
                                fold_mape_percent=np.asarray([errors[:, fold].mean(axis=1) for fold in folds]).T)
        self.cv_mape_percent_ = float(scores.min())
        self.config_ = configs[int(np.argmin(scores))]
        return self


class _RepeatedCandidates:
    """Candidate-class injection; the frozen repeated-CV arithmetic is retained."""

    def __init__(self, parameters, repeat_seeds, completed_groups, synthetic_parameters, group):
        self.parameters, self.repeat_seeds = parameters, repeat_seeds
        self.completed_groups, self.synthetic_parameters, self.group = completed_groups, synthetic_parameters, group

    def fit(self, X, y):
        started = time.time()
        predictions, scores, fold_scores = [], [], []
        self.cv_fold_indices_, self.repeat_fold_indices_ = [], []
        parameters = None
        for seed in self.repeat_seeds:
            arguments = dict(self.parameters, random_state=int(seed))
            arguments.update(self.synthetic_parameters)
            arguments["scope"] = "candidate_group_%d/repeat_%d" % (self.group, seed)
            base = _AdditiveCandidates(**arguments).fit(X, y)
            if parameters is not None and base.cv_results_["params"] != parameters:
                raise RuntimeError("Candidate grid changed across repetitions")
            parameters = base.cv_results_["params"]
            predictions.append(base.cv_predictions_)
            scores.append(base.cv_results_["mape_percent"])
            fold_scores.append(base.cv_results_["fold_mape_percent"])
            self.cv_fold_indices_.extend(base.cv_fold_indices_)
            self.repeat_fold_indices_.append(base.cv_fold_indices_)
        self.cv_predictions_ = np.mean(predictions, axis=0)
        self.cv_results_ = dict(params=parameters, mape_percent=np.mean(scores, axis=0),
                               fold_mape_percent=np.concatenate(fold_scores, axis=1))
        self.completed_groups.append(dict(n_training_rows=len(y), repeat_seeds=list(self.repeat_seeds),
                                          n_candidates=len(parameters), fit_seconds=time.time() - started))
        return self


class _NestedAdditiveEnsemble(_SyntheticPreparation, _RegressionCore):
    """Top-K model averaging and calibration evaluated by a separate meta CV."""

    def __init__(self, kernels=KERNELS, bandwidths=(0.3, 1.0, 3.0),
                 partial_feature_counts=(2, 4, 8), ridges=(0.001, 0.01, 0.1, 1.0),
                 consistencies=(0.01, 0.1, 1.0), target_transforms=('raw', 'log'),
                 full_weights=(0.5, 1.0), cv=5, synthetic_count=200, feature_clip=5.0,
                 random_state=0, ensemble_sizes=(1, 3, 5, 10), calibrations=(False, True),
                 meta_cv=5, repeat_seeds=(0, 1, 2)):
        _RegressionCore.__init__(self, bandwidths, partial_feature_counts, ridges,
                                 consistencies, target_transforms, full_weights, cv,
                                 synthetic_count, feature_clip, random_state)
        self.kernels = tuple(kernels)
        self.ensemble_sizes = tuple(ensemble_sizes)
        self.calibrations = tuple(calibrations)
        self.meta_cv = meta_cv
        self.repeat_seeds = tuple(repeat_seeds)

    def _validate(self, rows, features):
        _RegressionCore._validate(self, rows, features)
        if not self.kernels or len(set(self.kernels)) != len(self.kernels) or any(k not in KERNELS for k in self.kernels):
            raise ValueError('Invalid additive kernels')

    def _validate_ensemble(self, rows):
        if (not self.ensemble_sizes
                or any(int(value) != value or value < 1 for value in self.ensemble_sizes)
                or len(set(self.ensemble_sizes)) != len(self.ensemble_sizes)):
            raise ValueError("ensemble_sizes must contain unique positive integers")
        if (not self.calibrations or len(set(self.calibrations)) != len(self.calibrations)
                or any(not isinstance(value, (bool, np.bool_)) for value in self.calibrations)):
            raise ValueError("calibrations must contain unique boolean values")
        if int(self.meta_cv) != self.meta_cv or not 2 <= self.meta_cv <= rows:
            raise ValueError("meta_cv must be an integer between two and n_samples")
        smallest_meta_train = rows - int(np.ceil(float(rows) / self.meta_cv))
        if smallest_meta_train < max(int(self.cv), 4):
            raise ValueError("Too few training rows for the requested nested CV")

    @staticmethod
    def _rank_unique_candidates(base, y_values, maximum):
        predictions = np.asarray(base.cv_predictions_, dtype=float)
        scores = np.asarray(base.cv_results_["mape_percent"], dtype=float)
        scale = float(np.median(y_values))
        selected, normalized_selected = [], []
        for index in np.argsort(scores, kind="mergesort"):
            row = predictions[index]
            if not np.isfinite(scores[index]) or not np.all(np.isfinite(row)) or np.any(row <= 0):
                continue
            normalized = row / scale
            if any(np.allclose(normalized, previous, rtol=1e-10, atol=1e-12)
                   for previous in normalized_selected):
                continue
            selected.append(int(index))
            normalized_selected.append(normalized)
            if len(selected) >= maximum:
                break
        if not selected:
            raise FloatingPointError("No positive finite multi-kernel two-view candidates")
        configs = [ModelConfig(**base.cv_results_["params"][i]) for i in selected]
        return selected, configs

    def _refit_members(self, x_values, y_values, configs):
        normalized, synthetic, state = self._prepare_x(x_values, self.random_state)
        kernels, targets, blocks, members = {}, {}, {}, []
        for config in configs:
            key = (config.kernel, config.bandwidth)
            if key not in kernels:
                full, kernel_state = _fit_additive(normalized, config.bandwidth, config.kernel)
                kernels[key] = (full, _transform_additive(synthetic, kernel_state), kernel_state)
            if config.target_transform not in targets:
                t, center, scale = self._prepare_y(y_values, config.target_transform)
                targets[config.target_transform] = (t, center, scale, _partial_order(normalized, t, max(self._counts)))
            full, full_u, kernel_state = kernels[key]
            t, center, scale, order = targets[config.target_transform]
            selected = order[:config.partial_features]
            block_key = (key, config.target_transform, config.partial_features)
            if block_key not in blocks:
                supervised, agreement = _prepare_blocks(full, normalized[:, selected], full_u, synthetic[:, selected])
                rhs = np.r_[full.T @ t, normalized[:, selected].T @ t] / len(t)
                blocks[block_key] = (supervised, agreement, rhs)
            a, b = _solve_blocks(*blocks[block_key], config.ridge, config.consistency, full.shape[1])
            members.append(dict(config=config, kernel_state=kernel_state, selected=selected.copy(),
                                alpha=a, beta=b, y_center=center, y_scale=scale))
        return state, members

    def _predict_members(self, x_values, state, members):
        normalized = self._transform_x(x_values, state)
        cache, predictions = {}, []
        for member in members:
            config = member['config']
            key = (config.kernel, config.bandwidth)
            if key not in cache:
                cache[key] = _transform_additive(normalized, member['kernel_state'])
            full = cache[key] @ member['alpha']
            partial = normalized[:, member['selected']] @ member['beta']
            prediction = member['y_center'] + member['y_scale'] * (config.full_weight * full + (1-config.full_weight) * partial)
            predictions.append(self._inverse_y(prediction, config.target_transform))
        values = np.asarray(predictions)
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise FloatingPointError('Invalid additive member prediction')
        return values

    def fit(self, X, y):
        started = time.time()
        x_values = _check_x(X)
        y_values = np.asarray(y, dtype=float)
        if (y_values.ndim != 1 or len(y_values) != len(x_values)
                or not np.all(np.isfinite(y_values)) or np.any(y_values <= 0)):
            raise ValueError("y must be a matching finite, strictly positive vector")
        self._validate(len(y_values), x_values.shape[1])
        self._validate_ensemble(len(y_values))
        configs = [EnsembleConfig(int(size), bool(calibrate))
                   for size, calibrate in product(self.ensemble_sizes, self.calibrations)]
        maximum = max(self.ensemble_sizes)
        meta_predictions = np.empty((len(configs), len(y_values)))
        folds = np.array_split(np.random.RandomState(self.random_state).permutation(len(y_values)), int(self.meta_cv))
        self.cv_fold_indices_, self.meta_fold_diagnostics_ = [], []
        self.meta_inner_fold_indices_ = []
        for fold_number, validation in enumerate(folds):
            train = np.setdiff1d(np.arange(len(y_values)), validation)
            self.cv_fold_indices_.append((train.copy(), validation.copy()))
            fold_x, fold_y = x_values[train], y_values[train]
            base = self._base_estimator().fit(fold_x, fold_y)
            self.meta_inner_fold_indices_.append([
                (train[inner_train].copy(), train[inner_validation].copy())
                for inner_train, inner_validation in base.cv_fold_indices_
            ])
            indices, member_configs = self._rank_unique_candidates(base, fold_y, maximum)
            state, members = self._refit_members(fold_x, fold_y, member_configs)
            validation_members = self._predict_members(x_values[validation], state, members)
            fold_options = []
            for number, config in enumerate(configs):
                count = min(config.ensemble_size, len(indices))
                calibration_oof = np.mean(base.cv_predictions_[indices[:count]], axis=0)
                scalar = mape_calibration_scale(fold_y, calibration_oof) if config.calibrate else 1.0
                meta_predictions[number, validation] = scalar * np.mean(validation_members[:count], axis=0)
                fold_options.append(dict(ensemble_size=config.ensemble_size,
                                         effective_size=count, calibrate=config.calibrate,
                                         calibration_scale=float(scalar)))
            self.meta_fold_diagnostics_.append(dict(
                fold=fold_number, train_indices=train.tolist(), validation_indices=validation.tolist(),
                member_configs=[config._asdict() for config in member_configs],
                member_oof_mape_percent=[float(base.cv_results_["mape_percent"][i]) for i in indices],
                options=fold_options,
            ))
        if not np.all(np.isfinite(meta_predictions)) or np.any(meta_predictions <= 0):
            raise FloatingPointError("Ensemble meta-CV predictions are invalid")
        scores = np.asarray([_mape_percent(y_values, row) for row in meta_predictions])
        best = int(np.argmin(scores))
        self.best_config_ = self.config_ = configs[best]
        self.cv_mape_percent_ = float(scores[best])
        self.oof_prediction_ = meta_predictions[best].copy()
        self.cv_predictions_ = meta_predictions.copy()
        fold_scores = np.asarray([
            [_mape_percent(y_values[validation], row[validation]) for validation in folds]
            for row in meta_predictions
        ])
        self.cv_results_ = dict(params=[config._asdict() for config in configs],
                               mape_percent=scores, fold_mape_percent=fold_scores)
        base = self._base_estimator().fit(x_values, y_values)
        indices, member_configs = self._rank_unique_candidates(base, y_values, self.config_.ensemble_size)
        self.effective_ensemble_size_ = len(indices)
        self.member_configs_ = tuple(member_configs)
        self.member_weights_ = np.ones(len(indices)) / len(indices)
        self.base_oof_prediction_ = np.mean(base.cv_predictions_[indices], axis=0)
        self.calibration_scale_ = (mape_calibration_scale(y_values, self.base_oof_prediction_)
                                   if self.config_.calibrate else 1.0)
        self._state, self._members = self._refit_members(x_values, y_values, member_configs)
        self.selected_features_ = np.unique(np.concatenate([member["selected"] for member in self._members]))
        self.n_features_in_ = x_values.shape[1]
        self.fit_time_seconds_ = time.time() - started
        self.diagnostics_ = dict(
            algorithm="Top-K distinct kernel two-view OOF predictions averaged on original scale",
            selection="Nested supervised CV conditional on the fixed external feature pool",
            calibration="Weighted median(y/p; weights=p/y), fitted using inner OOF only",
            requested_ensemble_size=self.config_.ensemble_size,
            effective_ensemble_size=self.effective_ensemble_size_,
            calibration_enabled=self.config_.calibrate, calibration_scale=self.calibration_scale_,
            member_configs=[config._asdict() for config in member_configs],
            candidate_weights=self.member_weights_.tolist(),
            member_oof_mape_percent=[float(base.cv_results_["mape_percent"][i]) for i in indices],
            member_selected_features=[member["selected"].tolist() for member in self._members],
            meta_configurations=[config._asdict() for config in configs],
            meta_cv_mape_percent=scores.tolist(),
            n_meta_folds=len(folds), n_inner_folds=int(self.cv),
            n_training_rows=len(y_values), n_features=self.n_features_in_,
            fit_time_seconds=self.fit_time_seconds_,
            consistency_active=any(config.consistency > 0 for config in member_configs),
            interpretation="CV is conditional on the supplied pool; pool construction is external to this estimator",
        )
        return self

    def predict(self, X):
        if not hasattr(self, "_members"):
            raise RuntimeError("fit must be called before predict")
        x_values = _check_x(X)
        if x_values.shape[1] != self.n_features_in_:
            raise ValueError("X has the wrong feature count")
        predictions = self.calibration_scale_ * np.mean(
            self._predict_members(x_values, self._state, self._members), axis=0
        )
        if not np.all(np.isfinite(predictions)) or np.any(predictions <= 0):
            raise FloatingPointError("Ensemble predictions are invalid")
        return predictions


class ours_nonlinearMAPERegressor(_NestedAdditiveEnsemble):
    """Nonlinear regression using only caller-supplied synthetic features.

    ``fit(X, y, synthetic_X=pool)`` requires the complete raw pool. It never
    creates a replacement pool. ``synthetic_indices`` chooses the same rows
    in every internal fold and final refit (first synthetic_use_count rows
    if omitted). Defaults expect a pool of 200 rows and use 50 of them.

    prediction_branch='full' uses the nonlinear full view; 'partial' uses
    the selected linear view; 'average' gives both views weight 0.5 in each
    member's target-transform space. 'auto' selects weights from (0.5, 1.0).

    """

    def __init__(self, prediction_branch='average', kernels=KERNELS,
                 bandwidths=(0.3, 1.0, 3.0), partial_feature_counts=(2, 4, 8),
                 ridges=(0.001, 0.01, 0.1, 1.0), consistencies=(0.01, 0.1, 1.0),
                 target_transforms=('raw', 'log'), full_weights=None, cv=5,
                 synthetic_count=200, synthetic_use_count=50, synthetic_indices=None,
                 feature_clip=5.0, random_state=0,
                 ensemble_sizes=(1, 3, 5, 10), calibrations=(False, True),
                 meta_cv=5, repeat_seeds=(0, 1, 2), feature_names=None):
        rules = {'average': (0.5,), 'full': (1.0,), 'partial': (0.0,),
                 'auto': (0.5, 1.0)}
        if prediction_branch not in rules:
            raise ValueError('prediction_branch must be average, full, partial or auto')
        prescribed = rules[prediction_branch]
        if full_weights is not None and tuple(full_weights) != prescribed:
            raise ValueError('full_weights conflicts with prediction_branch=%r; expected %r'
                             % (prediction_branch, prescribed))
        self.prediction_branch = prediction_branch
        _NestedAdditiveEnsemble.__init__(
            self, kernels, bandwidths, partial_feature_counts, ridges, consistencies,
            target_transforms, prescribed, cv, synthetic_count, feature_clip,
            random_state, ensemble_sizes, calibrations, meta_cv, repeat_seeds)
        self._configure_synthetic(feature_names, synthetic_use_count, synthetic_indices)

    def _base_estimator(self):
        parameters = {name: getattr(self, name) for name in (
            'kernels', 'bandwidths', 'partial_feature_counts', 'ridges', 'consistencies',
            'target_transforms', 'full_weights', 'cv', 'synthetic_count', 'feature_clip')}
        synthetic_parameters = dict(
            synthetic_X=self._synthetic_pool, feature_names=self.feature_names,
            synthetic_use_count=self.synthetic_use_count, synthetic_indices=self.synthetic_indices,
            preparation_events=self._preparation_events)
        group = self._candidate_group
        self._candidate_group += 1
        self._pool_scope = 'member_refit_group_%d' % group
        return _RepeatedCandidates(parameters, self.repeat_seeds, self.repeat_groups_,
                                   synthetic_parameters, group)

    def fit(self, X, y, synthetic_X=None):
        """Fit supplied real observations and a required fixed synthetic pool."""
        values = _check_x(X)
        if synthetic_X is None:
            raise ValueError('synthetic_X is required; this module only consumes existing samples')
        external = _check_x(synthetic_X)
        self._synthetic_pool = external.copy()
        self._synthetic_pool.setflags(write=False)
        self._validate_synthetic(values.shape[1])
        if (not self.repeat_seeds or len(set(self.repeat_seeds)) != len(self.repeat_seeds)
                or any(not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2 ** 32
                       for seed in self.repeat_seeds)):
            raise ValueError('repeat_seeds must contain unique integers in [0, 2**32)')
        self._preparation_events, self.repeat_groups_ = [], []
        self._candidate_group = 0
        _NestedAdditiveEnsemble.fit(self, values, y)
        if self._last_train_hash != _array_hash(values):
            raise RuntimeError('The final fit does not correspond to the supplied real training X')
        self.preparation_events_ = list(self._preparation_events)
        self.diagnostics_.update(
            algorithm='Additive full-view and selected linear-view joint regression',
            prediction_branch=self.prediction_branch, effective_full_weights=list(self.full_weights),
            full_geometry='Training-only duplicate removal; additive coordinate kernels',
            ranking='Mean candidate OOF MAPE over fixed repeated inner CV',
            repeat_seeds=[int(seed) for seed in self.repeat_seeds],
            repeat_groups=list(self.repeat_groups_),
            n_inner_repeats=len(self.repeat_seeds), n_inner_folds_per_repeat=int(self.cv),
            synthetic_source='Caller-supplied feature pool, shared by all folds and final refit',
            synthetic_count=int(self.synthetic_count), synthetic_use_count=int(self.synthetic_use_count),
            selected_synthetic_indices=self.selected_synthetic_indices_.tolist(),
            synthetic_labels=False, synthetic_pool_sha256=_array_hash(self._synthetic_pool),
            preparation_count=len(self.preparation_events_), preparation_events=self.preparation_events_,
            cv_pool_policy='Conditional CV with fixed external rows; no fold-local sample creation',
            consistency_pool='Real train plus selected external features, centered after train-only scaling',
            final_refit='One full-training refit per selected configuration')
        return self


def _ours_nonlinear_integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("%s must be an integer" % name)
    if int(value) < minimum:
        raise ValueError("%s must be at least %d" % (name, minimum))
    return int(value)


def _ours_nonlinear_indices(values, name):
    """Accept integer-valued CSV floats without truncating fractional indices."""
    values = list(values)
    if not values:
        raise ValueError("%s cannot be empty" % name)
    checked = []
    for value in values:
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value) or value != np.trunc(value):
                raise ValueError("%s must contain finite integer-valued indices" % name)
            value = int(value)
        value = _ours_nonlinear_integer(value, name, minimum=-(2 ** 63))
        if value > 2 ** 63 - 1:
            raise ValueError("%s contains an index outside the int64 range" % name)
        checked.append(value)
    return np.asarray(checked, dtype=np.int64)


def ours_nonlinear_mape(
    data_samples,
    index,
    L,
    U,
    random_index_smote,
    random_index,
    estimator=None,
    synthetic_dir="./syn_data",
    feature_columns=None,
    target_column="cond",
):
    """Fit and evaluate one split using the existing experiment call shape.

    ``L`` is the real training count and ``U`` is the real test count, NOT
    the synthetic count. Real rows use DataFrame index labels: the first L
    and last U entries of ``random_index``. Synthetic rows use zero-based
    positions in ``synthetic_dir/result{index}.csv``; their supplied order is
    retained. A CSV has no header/index and the same columns, in the same
    order, as ``data_samples``. It must have been generated using only this
    split's real training rows. Only its feature columns enter training.

    Every internal fold and final refit uses the same selected external
    feature rows. Real-data scaling and supervised fitting remain local to
    each training fold. CV is conditional on this fixed pool. No samples,
    output files, cache files or temporary directories are created here.

    Returns the established result dictionary. ``mape_fraction`` is on the
    0--1 scale (0.20 means 20%); ``mape_percent`` is on the 0--100 scale.
    The supplied estimator is fitted in place. Pool size, selected rows and
    feature names come from this call. A missing CSV raises FileNotFoundError.

    Branches: ``full`` uses the nonlinear full view, ``partial`` uses the
    selected-feature view, and ``average`` combines the two equally in each
    member's target-transform space before inversion. On a log target this
    is a geometric, not arithmetic, combination on the original scale.
    ``auto`` selects full-view weights from (0.5, 1.0). The branch is set before CV;
    changing it requires refitting.
    """
    import pandas as pd

    index = _ours_nonlinear_integer(index, "index")
    L = _ours_nonlinear_integer(L, "L", minimum=3)
    U = _ours_nonlinear_integer(U, "U", minimum=1)
    if not isinstance(data_samples, pd.DataFrame):
        raise TypeError("data_samples must be a pandas DataFrame")
    if not data_samples.index.is_unique or not data_samples.columns.is_unique:
        raise ValueError("data_samples must have unique index labels and columns")
    if target_column not in data_samples.columns:
        raise ValueError("target_column is missing from data_samples")
    order = _ours_nonlinear_indices(random_index, "random_index")
    if L + U > len(order):
        raise ValueError("L + U exceeds the split length")
    train_index, test_index = order[:L], order[-U:]
    used = np.concatenate((train_index, test_index))
    if len(np.unique(used)) != L + U:
        raise ValueError("training and test index labels must be unique and disjoint")
    if not np.all(pd.Index(used).isin(data_samples.index)):
        raise ValueError("random_index contains labels missing from data_samples.index")

    forbidden = {target_column, "Cyclelife", "cycle_log"}
    if feature_columns is None:
        feature_columns = [column for column in data_samples.columns
                           if column not in forbidden and not str(column).startswith("Unnamed:")]
    else:
        feature_columns = list(feature_columns)
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature_columns must be nonempty and unique")
    if any(column not in data_samples.columns for column in feature_columns):
        raise ValueError("feature_columns contains a missing column")
    if any(column in forbidden or str(column).startswith("Unnamed:") for column in feature_columns):
        raise ValueError("target-derived and CSV index columns cannot be features")

    synthetic_path = Path(synthetic_dir) / ("result%d.csv" % index)
    if not synthetic_path.is_file():
        raise FileNotFoundError("Synthetic data file does not exist: %s" % synthetic_path)
    pool = np.loadtxt(str(synthetic_path), delimiter=",", ndmin=2)
    if pool.ndim != 2 or pool.shape[0] < 1 or pool.shape[1] != len(data_samples.columns):
        raise ValueError("Synthetic CSV columns must match all data_samples columns in order")
    selected = (np.arange(len(pool), dtype=np.int64) if random_index_smote is None
                else _ours_nonlinear_indices(random_index_smote, "random_index_smote"))
    if len(np.unique(selected)) != len(selected) or selected.min() < 0 or selected.max() >= len(pool):
        raise ValueError("random_index_smote must contain unique positions within the synthetic CSV")
    positions = [data_samples.columns.get_loc(column) for column in feature_columns]
    synthetic_X = pool[:, positions]
    if not np.all(np.isfinite(synthetic_X)):
        raise ValueError("Synthetic feature columns must contain only finite values")

    model = estimator if estimator is not None else ours_nonlinearMAPERegressor()
    model.synthetic_count = len(pool)
    model.synthetic_use_count = len(selected)
    model.synthetic_indices = tuple(int(v) for v in selected)
    model.feature_names = tuple(feature_columns)
    train = data_samples.loc[train_index]
    model.fit(train[feature_columns].to_numpy(dtype=float),
              train[target_column].to_numpy(dtype=float), synthetic_X=synthetic_X)

    # Test values are accessed only after every fit and model-selection step.
    test = data_samples.loc[test_index]
    actual = test[target_column].to_numpy(dtype=float)
    if not np.all(np.isfinite(actual)) or np.any(actual <= 0):
        raise ValueError("Test targets must be positive and finite")
    prediction = np.asarray(model.predict(test[feature_columns].to_numpy(dtype=float)), dtype=float)
    if prediction.shape != actual.shape or not np.all(np.isfinite(prediction)):
        raise FloatingPointError("Invalid prediction shape or non-finite values")
    mape_fraction = float(np.mean(np.abs(actual - prediction) / actual))
    return dict(
        mape_fraction=mape_fraction, mape_percent=100.0 * mape_fraction,
        rmse=float(np.sqrt(np.mean((actual - prediction) ** 2))),
        mae=float(np.mean(np.abs(actual - prediction))),
        prediction=prediction, actual=actual, model=model,
        train_index=train_index.copy(), test_index=test_index.copy(),
        synthetic_path=str(synthetic_path), synthetic_row_indices=selected.copy(),
        feature_columns=list(feature_columns),
    )
