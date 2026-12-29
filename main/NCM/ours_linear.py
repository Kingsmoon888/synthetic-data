"""
Try our updated model, which eliminates the potential instability during inversion seen in the previous version, resulting in enhanced performance.

Example::

    from ours_linear import ours_linear_mape, ours_linearMAPERegressor

    ours_linear_result = ours_linear_mape(
        data_samples=data_samples, index=i, L=labeled_num, U=unlabeled_num,
        random_index_smote=random_index_smote[i][:sweep_num],
        random_index=random_index[i],
        estimator=ours_linearMAPERegressor(),
        synthetic_dir="./syn_data_VAE",
    )
"""

from __future__ import print_function

from collections import namedtuple
from itertools import product
import os

import numpy as np


EPSILON = 1e-12
ours_linearConfig = namedtuple(
    "ours_linearConfig",
    ["partial_features", "variance_ratio", "alpha_ridge", "consistency", "beta_ridge"],
)


def mape_percent(y_true, y_pred, epsilon=EPSILON):
    """Return mean absolute percentage error on a 0--100 percent scale."""
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if actual.size == 0:
        raise ValueError("y_true and y_pred cannot be empty")
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("y_true and y_pred must contain only finite values")
    if not np.isfinite(epsilon) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    denominator = np.maximum(np.abs(actual), float(epsilon))
    return float(100.0 * np.mean(np.abs(actual - predicted) / denominator))


def _as_2d_float(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError("{} must be a two-dimensional array".format(name))
    if not np.all(np.isfinite(array)):
        raise ValueError("{} contains NaN or infinite values".format(name))
    return array


def _as_1d_float(values, name):
    array = np.asarray(values, dtype=float).reshape(-1)
    if not np.all(np.isfinite(array)):
        raise ValueError("{} contains NaN or infinite values".format(name))
    return array


def _safe_sample_scale(values):
    if len(values) < 2:
        return np.ones(values.shape[1], dtype=float)
    scale = np.std(values, axis=0, ddof=1)
    return np.where(np.isfinite(scale) & (scale > EPSILON), scale, 1.0)


def _top_correlated_features(x_values, y_values, count):
    """Select a small, stable partial view."""
    scores = np.zeros(x_values.shape[1], dtype=float)
    y_scale = float(np.std(y_values))
    if y_scale <= EPSILON:
        return np.arange(min(count, x_values.shape[1]), dtype=int)
    for column in range(x_values.shape[1]):
        if np.std(x_values[:, column]) <= EPSILON:
            continue
        correlation = np.corrcoef(x_values[:, column], y_values)[0, 1]
        if np.isfinite(correlation):
            scores[column] = abs(correlation)
    # mergesort makes ties deterministic.
    return np.argsort(scores, kind="mergesort")[-count:]


def _solve_ours_linear(prepared, config, jitter):
    x_labeled = prepared["x_labeled"]
    z_labeled = prepared["z_labeled"]
    y_labeled = prepared["y_labeled"]
    x_synthetic = prepared["x_synthetic"]
    z_synthetic = prepared["z_synthetic"]
    labeled_count = float(len(x_labeled))
    synthetic_count = float(max(len(x_synthetic), 1))
    x_width = x_labeled.shape[1]
    z_width = z_labeled.shape[1]

    full_weight = 1.0 / config.variance_ratio
    partial_weight = 1.0
    consistency_weight = config.consistency / (1.0 + config.variance_ratio)

    matrix = np.zeros((x_width + z_width, x_width + z_width), dtype=float)
    matrix[:x_width, :x_width] = (
        full_weight * np.dot(x_labeled.T, x_labeled) / labeled_count
    )
    matrix[x_width:, x_width:] = (
        partial_weight * np.dot(z_labeled.T, z_labeled) / labeled_count
    )
    if len(x_synthetic) and consistency_weight:
        matrix[:x_width, :x_width] += (
            consistency_weight * np.dot(x_synthetic.T, x_synthetic) / synthetic_count
        )
        cross = consistency_weight * np.dot(x_synthetic.T, z_synthetic) / synthetic_count
        matrix[:x_width, x_width:] -= cross
        matrix[x_width:, :x_width] -= cross.T
        matrix[x_width:, x_width:] += (
            consistency_weight * np.dot(z_synthetic.T, z_synthetic) / synthetic_count
        )
    matrix[:x_width, :x_width] += (
        np.eye(x_width) * full_weight * config.alpha_ridge
    )
    matrix[x_width:, x_width:] += (
        np.eye(z_width) * partial_weight * config.beta_ridge
    )
    diagonal_scale = max(float(np.trace(matrix)) / len(matrix), 1.0)
    matrix += np.eye(len(matrix)) * float(jitter) * diagonal_scale

    right_hand_side = np.zeros(x_width + z_width, dtype=float)
    right_hand_side[:x_width] = (
        full_weight * np.dot(x_labeled.T, y_labeled) / labeled_count
    )
    right_hand_side[x_width:] = (
        partial_weight * np.dot(z_labeled.T, y_labeled) / labeled_count
    )

    def augmented_lstsq():
        zeros_labeled_x = np.zeros((len(x_labeled), x_width), dtype=float)
        zeros_labeled_z = np.zeros((len(z_labeled), z_width), dtype=float)
        blocks = [
            np.hstack((x_labeled, zeros_labeled_z))
            * np.sqrt(full_weight / labeled_count),
            np.hstack((zeros_labeled_x, z_labeled))
            * np.sqrt(partial_weight / labeled_count),
        ]
        targets = [
            y_labeled * np.sqrt(full_weight / labeled_count),
            y_labeled * np.sqrt(partial_weight / labeled_count),
        ]
        if len(x_synthetic) and consistency_weight:
            blocks.append(
                np.hstack((x_synthetic, -z_synthetic))
                * np.sqrt(consistency_weight / synthetic_count)
            )
            targets.append(np.zeros(len(x_synthetic), dtype=float))
        blocks.extend(
            [
                np.hstack((np.eye(x_width), np.zeros((x_width, z_width))))
                * np.sqrt(full_weight * config.alpha_ridge),
                np.hstack((np.zeros((z_width, x_width)), np.eye(z_width)))
                * np.sqrt(partial_weight * config.beta_ridge),
                np.eye(x_width + z_width) * np.sqrt(float(jitter) * diagonal_scale),
            ]
        )
        targets.extend(
            [
                np.zeros(x_width, dtype=float),
                np.zeros(z_width, dtype=float),
                np.zeros(x_width + z_width, dtype=float),
            ]
        )
        return np.linalg.lstsq(np.vstack(blocks), np.concatenate(targets), rcond=None)[0]

    try:
        solution = np.linalg.solve(matrix, right_hand_side)
    except np.linalg.LinAlgError:
        solution = augmented_lstsq()
    if not np.all(np.isfinite(solution)):
        solution = augmented_lstsq()
    residual = np.linalg.norm(np.dot(matrix, solution) - right_hand_side)
    residual_scale = 1.0 + np.linalg.norm(right_hand_side)
    if not np.isfinite(residual) or residual > 1e-7 * residual_scale:
        solution = augmented_lstsq()
    if not np.all(np.isfinite(solution)):
        raise FloatingPointError("ours_linear solver produced non-finite coefficients")
    return solution[:x_width], solution[x_width:]


class ours_linearMAPERegressor(object):
    """Fit a full and a partial model with a shared cycle-life correction.

    The default assumes very atypical feature vectors signal shorter life.
    Set ``use_offset=False`` to disable that assumption. By default, leave-one-out
    MAPE in the original target units selects among 81 configurations.
    Supplying a single configuration skips cross-validation.
    """

    def __init__(
        self,
        partial_feature_counts=(5,),
        variance_ratios=(0.3, 1.0, 3.0),
        alpha_ridges=(0.1, 0.3, 1.0),
        consistencies=(3.0, 10.0, 30.0),
        beta_ridges=(0.1, 0.3, 1.0),
        prediction_branch="average",
        log_target=True,
        feature_clip=1.0,
        prediction_clip_sigma=None,
        jitter=1e-10,
        use_offset=True,
    ):
        if prediction_branch not in ("full", "partial", "average"):
            raise ValueError("prediction_branch must be 'full', 'partial', or 'average'")
        self.partial_feature_counts = tuple(int(value) for value in partial_feature_counts)
        self.variance_ratios = tuple(float(value) for value in variance_ratios)
        self.alpha_ridges = tuple(float(value) for value in alpha_ridges)
        self.consistencies = tuple(float(value) for value in consistencies)
        self.beta_ridges = tuple(float(value) for value in beta_ridges)
        self.prediction_branch = prediction_branch
        self.log_target = bool(log_target)
        self.feature_clip = feature_clip
        self.prediction_clip_sigma = prediction_clip_sigma
        self.jitter = float(jitter)
        self.use_offset = bool(use_offset)

    def _validate_hyperparameters(self, feature_count):
        if not self.partial_feature_counts:
            raise ValueError("partial_feature_counts cannot be empty")
        if min(self.partial_feature_counts) < 1 or max(self.partial_feature_counts) > feature_count:
            raise ValueError("partial feature counts must be between 1 and n_features")
        numeric_groups = (
            self.variance_ratios, self.alpha_ridges,
            self.beta_ridges, self.consistencies,
        )
        if any(not group for group in numeric_groups):
            raise ValueError("hyperparameter grids cannot be empty")
        if any(not np.all(np.isfinite(group)) for group in numeric_groups):
            raise ValueError("hyperparameter grids must contain only finite values")
        positive_groups = (self.variance_ratios, self.alpha_ridges, self.beta_ridges)
        if any(min(group) <= 0.0 for group in positive_groups):
            raise ValueError("variance ratios and ridge values must be positive")
        if min(self.consistencies) < 0.0:
            raise ValueError("consistency values must be non-negative")
        if not np.isfinite(self.jitter) or self.jitter < 0.0:
            raise ValueError("jitter must be finite and non-negative")
        for name, value in (
            ("feature_clip", self.feature_clip),
            ("prediction_clip_sigma", self.prediction_clip_sigma),
        ):
            if value is not None and (not np.isfinite(value) or float(value) <= 0.0):
                raise ValueError("{} must be finite and positive or None".format(name))

    def _transform_target(self, target):
        if self.log_target:
            if np.any(target <= 0.0):
                raise ValueError("log_target=True requires strictly positive targets")
            return np.log(target)
        return target.copy()

    def _offset(self, x, location, scale):
        if not self.use_offset:
            return np.ones(len(x))
        z = (x - location) / scale
        distance = np.sqrt(np.mean(z ** 2, axis=1))
        return np.sqrt(3.0 / np.maximum(3.0, distance))

    def _prepare(self, x_labeled, y_labeled, x_synthetic, partial_count):
        # Estimate the correction separately inside each training fold. Trim
        # only for the scale estimate, keeping every row in the regression.
        location = np.median(x_labeled, axis=0)
        deviations = np.sort(np.abs(x_labeled - location), axis=0)[:-1]
        scale = np.sqrt(np.mean(deviations ** 2, axis=0))
        robust_scale = np.where(scale > EPSILON, scale, np.inf)
        offset = self._offset(x_labeled, location, robust_scale)
        transformed_y = self._transform_target(y_labeled / offset)

        # Bound heavy-tailed synthetic draws before estimating pooled scales.
        x_synthetic = np.clip(x_synthetic, x_labeled.min(axis=0), x_labeled.max(axis=0))
        x_center = np.mean(x_labeled, axis=0)
        # The evaluation pool is deliberately absent here.  Synthetic X affects
        # the scale and consistency loss; labeled X determines the center.
        pooled_x = np.vstack((x_labeled, x_synthetic)) if len(x_synthetic) else x_labeled
        x_scale = _safe_sample_scale(pooled_x)
        y_center = float(np.mean(transformed_y))
        y_scale = float(_safe_sample_scale(transformed_y.reshape(-1, 1))[0])

        normalized_labeled = (x_labeled - x_center) / x_scale
        normalized_synthetic = (x_synthetic - x_center) / x_scale
        if self.feature_clip is not None:
            bound = float(self.feature_clip)
            normalized_labeled = np.clip(normalized_labeled, -bound, bound)
            normalized_synthetic = np.clip(normalized_synthetic, -bound, bound)
        selected = _top_correlated_features(x_labeled, transformed_y, partial_count)
        return {
            "location": location,
            "robust_scale": robust_scale,
            "x_labeled": normalized_labeled,
            "z_labeled": normalized_labeled[:, selected],
            "y_labeled": (transformed_y - y_center) / y_scale,
            "x_synthetic": normalized_synthetic,
            "z_synthetic": normalized_synthetic[:, selected],
            "selected": selected,
            "x_center": x_center,
            "x_scale": x_scale,
            "y_center": y_center,
            "y_scale": y_scale,
        }

    def _configs(self):
        return [
            ours_linearConfig(*values)
            for values in product(
                self.partial_feature_counts,
                self.variance_ratios,
                self.alpha_ridges,
                self.consistencies,
                self.beta_ridges,
            )
        ]

    def _combine_prediction(self, full_prediction, partial_prediction):
        if self.prediction_branch == "full":
            return full_prediction
        if self.prediction_branch == "partial":
            return partial_prediction
        return 0.5 * (full_prediction + partial_prediction)

    def _inverse_target(self, prediction, y_center, y_scale):
        transformed = np.asarray(prediction, dtype=float)
        if self.prediction_clip_sigma is not None:
            radius = float(self.prediction_clip_sigma) * y_scale
            transformed = np.clip(transformed, y_center - radius, y_center + radius)
        if self.log_target:
            return np.exp(np.clip(transformed, -30.0, 30.0))
        return transformed

    def _predict_from_state(self, x_values, state):
        normalized = (x_values - state["x_center"]) / state["x_scale"]
        if self.feature_clip is not None:
            bound = float(self.feature_clip)
            normalized = np.clip(normalized, -bound, bound)
        full_transformed = state["y_center"] + state["y_scale"] * np.dot(
            normalized, state["alpha"]
        )
        partial_transformed = state["y_center"] + state["y_scale"] * np.dot(
            normalized[:, state["selected"]], state["beta"]
        )
        combined = self._combine_prediction(full_transformed, partial_transformed)
        prediction = self._inverse_target(combined, state["y_center"], state["y_scale"])
        return prediction * self._offset(x_values, state["location"], state["robust_scale"])

    def _select_config(self, x_labeled, y_labeled, x_synthetic, configs):
        predictions = np.empty((len(configs), len(y_labeled)), dtype=float)
        for held_out in range(len(y_labeled)):
            fit_index = np.delete(np.arange(len(y_labeled)), held_out)
            prepared_by_count = {}
            for partial_count in self.partial_feature_counts:
                prepared_by_count[partial_count] = self._prepare(
                    x_labeled[fit_index], y_labeled[fit_index],
                    x_synthetic, partial_count,
                )
            for config_number, config in enumerate(configs):
                prepared = prepared_by_count[config.partial_features]
                alpha, beta = _solve_ours_linear(prepared, config, self.jitter)
                state = dict(prepared)
                state.update({"alpha": alpha, "beta": beta})
                predictions[config_number, held_out] = self._predict_from_state(
                    x_labeled[[held_out]], state
                )[0]
        scores = np.asarray(
            [mape_percent(y_labeled, prediction) for prediction in predictions]
        )
        best = int(np.argmin(scores))
        return configs[best], float(scores[best])

    def fit(self, x_labeled, y_labeled, x_synthetic):
        """Fit with real labels and synthetic features, allowing (0, p) for ablation."""
        x_labeled = _as_2d_float(x_labeled, "x_labeled")
        x_synthetic = _as_2d_float(x_synthetic, "x_synthetic")
        y_labeled = _as_1d_float(y_labeled, "y_labeled")
        if len(x_labeled) != len(y_labeled):
            raise ValueError("x_labeled and y_labeled have different row counts")
        if x_labeled.shape[1] != x_synthetic.shape[1]:
            raise ValueError("labeled and synthetic feature widths differ")
        if len(y_labeled) < 3:
            raise ValueError("ours_linear requires at least three labeled rows")
        self._validate_hyperparameters(x_labeled.shape[1])

        configs = self._configs()
        if len(configs) == 1:
            self.config_, self.cv_mape_percent_ = configs[0], None
        else:
            self.config_, self.cv_mape_percent_ = self._select_config(
                x_labeled, y_labeled, x_synthetic, configs
            )
        prepared = self._prepare(
            x_labeled, y_labeled, x_synthetic, self.config_.partial_features
        )
        alpha, beta = _solve_ours_linear(prepared, self.config_, self.jitter)
        self._state = dict(prepared)
        self._state.update({"alpha": alpha, "beta": beta})
        self.location_ = prepared["location"].copy()
        self.robust_scale_ = prepared["robust_scale"].copy()
        self.selected_features_ = prepared["selected"].copy()
        self.alpha_ = alpha.copy()
        self.beta_ = beta.copy()
        self.n_features_in_ = x_labeled.shape[1]
        return self

    def predict(self, x_values):
        if not hasattr(self, "_state"):
            raise RuntimeError("fit must be called before predict")
        x_values = _as_2d_float(x_values, "x_values")
        if x_values.shape[1] != self.n_features_in_:
            raise ValueError("x_values has the wrong number of features")
        return self._predict_from_state(x_values, self._state)


def _resolve_feature_columns(data_samples, feature_columns, target_column):
    forbidden = {target_column, "Cyclelife", "cycle_log"}
    if feature_columns is None:
        feature_columns = [
            column for column in data_samples.columns
            if column not in forbidden and not str(column).startswith("Unnamed:")
        ]
    else:
        feature_columns = list(feature_columns)
        leaked = [column for column in feature_columns if column in forbidden]
        if leaked:
            raise ValueError("target-derived columns cannot be features: {}".format(leaked))
    if not feature_columns:
        raise ValueError("feature_columns cannot be empty")
    missing = [column for column in feature_columns if column not in data_samples.columns]
    if missing:
        raise ValueError("feature columns are missing from data_samples: {}".format(missing))
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature_columns cannot contain duplicates")
    return feature_columns


def load_synthetic_features(
    data_samples,
    synthetic_index,
    synthetic_row_indices=None,
    synthetic_dir="syn_data",
    feature_columns=None,
    target_column="Cyclelife",
):
    """Load feature columns from ``syn_data/result{synthetic_index}.csv``.

    Generated target columns are explicitly ignored.  Row selectors are CSV row
    positions, not indices from the real dataset.
    """
    feature_columns = _resolve_feature_columns(
        data_samples, feature_columns, target_column
    )
    try:
        numeric_index = int(synthetic_index)
    except (TypeError, ValueError):
        raise ValueError("synthetic_index must be a non-negative integer")
    if numeric_index < 0 or numeric_index != synthetic_index:
        raise ValueError("synthetic_index must be a non-negative integer")
    path = os.path.join(str(synthetic_dir), "result{}.csv".format(numeric_index))
    if not os.path.isfile(path):
        raise IOError("synthetic data file does not exist: {}".format(path))
    values = np.atleast_2d(np.loadtxt(path, delimiter=","))
    data_columns = list(data_samples.columns)
    if values.shape[1] != len(data_columns):
        raise ValueError(
            "synthetic file has {} columns; expected {} matching data_samples".format(
                values.shape[1], len(data_columns)
            )
        )
    positions = [data_columns.index(column) for column in feature_columns]
    features = values[:, positions]
    if synthetic_row_indices is None:
        selected_rows = np.arange(len(features), dtype=int)
    else:
        raw_rows = np.asarray(synthetic_row_indices).reshape(-1)
        if raw_rows.size == 0 or not np.all(np.isfinite(raw_rows.astype(float))):
            raise ValueError("synthetic_row_indices must be non-empty and finite")
        selected_rows = raw_rows.astype(int)
        if not np.all(raw_rows.astype(float) == selected_rows.astype(float)):
            raise ValueError("synthetic_row_indices must contain integers")
        if len(np.unique(selected_rows)) != len(selected_rows):
            raise ValueError("synthetic_row_indices cannot contain duplicates")
        if np.min(selected_rows) < 0 or np.max(selected_rows) >= len(features):
            raise ValueError("synthetic_row_indices are outside the synthetic file")
    selected = features[selected_rows]
    if not np.all(np.isfinite(selected)):
        raise ValueError("selected synthetic features contain NaN or infinite values")
    return selected.astype(float), path, selected_rows


def run_ours_linear_mape(
    data_samples,
    random_index,
    synthetic_index,
    synthetic_row_indices=None,
    labeled_count=10,
    test_count=30,
    synthetic_dir="syn_data",
    feature_columns=None,
    target_column="Cyclelife",
    estimator=None,
):
    """Fit ours_linear from labeled data plus synthetic X, then evaluate one split.

    Real test X is accessed only after ``model.fit`` has completed.  Returns both
    MAPE units explicitly: ``mape_fraction`` (e.g. 0.15) and ``mape_percent``
    (e.g. 15.0).
    """
    indices = np.asarray(random_index, dtype=int).reshape(-1)
    if int(labeled_count) < 3 or int(test_count) < 1:
        raise ValueError("labeled_count must be at least 3 and test_count must be positive")
    required = int(labeled_count) + int(test_count)
    if required > len(indices):
        raise ValueError("labeled_count + test_count exceeds the split length")
    train_index = indices[: int(labeled_count)]
    test_index = indices[-int(test_count):]
    if len(np.unique(np.concatenate((train_index, test_index)))) != required:
        raise ValueError("training and test indices must be unique and disjoint")
    feature_columns = _resolve_feature_columns(
        data_samples, feature_columns, target_column
    )

    # Do not read test rows before fitting.
    train_frame = data_samples.loc[train_index]
    x_train = train_frame[feature_columns].values.astype(float)
    y_train = train_frame[target_column].values.astype(float)
    x_synthetic, synthetic_path, selected_synthetic_rows = load_synthetic_features(
        data_samples=data_samples,
        synthetic_index=synthetic_index,
        synthetic_row_indices=synthetic_row_indices,
        synthetic_dir=synthetic_dir,
        feature_columns=feature_columns,
        target_column=target_column,
    )

    model = estimator if estimator is not None else ours_linearMAPERegressor()
    model.fit(x_train, y_train, x_synthetic)

    # Test X is used only as an inference input after all fitting and CV.
    test_frame = data_samples.loc[test_index]
    x_test = test_frame[feature_columns].values.astype(float)
    y_test = test_frame[target_column].values.astype(float)
    prediction = model.predict(x_test)
    score = mape_percent(y_test, prediction)
    return {
        "mape_fraction": score / 100.0,
        "mape_percent": score,
        "prediction": prediction,
        "actual": y_test,
        "model": model,
        "train_index": train_index,
        "test_index": test_index,
        "synthetic_path": synthetic_path,
        "synthetic_row_indices": selected_synthetic_rows,
        "feature_columns": list(feature_columns),
    }


def ours_linear_mape(
    data_samples,
    index,
    L,
    U,
    random_index_smote,
    random_index,
    estimator=None,
    synthetic_dir="./syn_data",
    feature_columns=None,
    target_column="Cyclelife",
):
    """Fit and evaluate one split using the ours_linear entry point.

    ``L`` is the real training count and ``U`` is the real test count.
    ``index`` selects ``synthetic_dir/result{index}.csv``.
    ``random_index_smote`` selects zero-based synthetic CSV row positions;
    pass None to use all synthetic rows. Real rows use DataFrame index labels:
    the first L and last U entries of ``random_index``.

    The default target column is ``Cyclelife``, matching the original linear entry point.
    Pass ``target_column`` explicitly to use a different target. The supplied
    estimator is fitted in place and the existing result dictionary is returned.

    """
    return run_ours_linear_mape(
        data_samples=data_samples,
        random_index=random_index,
        synthetic_index=index,
        synthetic_row_indices=random_index_smote,
        labeled_count=L,
        test_count=U,
        synthetic_dir=synthetic_dir,
        feature_columns=feature_columns,
        target_column=target_column,
        estimator=estimator,
    )
