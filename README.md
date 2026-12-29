## Installation
* We recommend you to use an Anaconda virtual environment. Install Python >= 3.9, and run：

```
pip install -r requirements.txt
```
Normally, this installation takes about 10 to 20 minutes.

## System Requirements

The framework has been tested and verified under the following hardware configuration:

- CPU: 13th Gen Intel(R) Core(TM) i9-13900 @ 2.00 GHz

- Memory (RAM): 64 GB

## Repository Structure

This repository provides datasets, synthetic data, and machine learning framework for predicting the lifetime of LFP and NCM batteries and the ionic conductivity of NASICON materials. The corresponding data and code are organized into three separate folders under the `main` directory:

- LFP (Lithium Iron Phosphate)
- NCM (Lithium Nickel Cobalt Manganese Oxide)
- NASICON (Sodium Superionic Conductor)

For each scenario, the repository contains:
- `utils` - Core functions for the Variational Autoencoder (VAE)
- `data_lebeled.csv` - Original label data
- `index.csv` - Dataset split information
- `syn_data.zip` - Generated datasets using multiple generation strategies
- `data_gen.py` - Script for executing the data generation process
- `solve_loss.py` and `SFS.py`- Core functions for our method
- `main.py` - Main implementation code

The main function of the proposed method is included in the file main.py. For each chemistry, given the labeled real data and unlabeled synthetic data as well as the test data, it triggers the training of our prediction model and baseline models, and returns the test error measured using MAPE.

## Usage

To run the code, you can either execute the main script directly using the pre-generated data or generate new synthetic data first.

Option 1: Run with pre-generated data

```
python main.py
```

Option 2: Generate new data, then run

```
python data_gen.py
python main.py
```
The typical runtime for a single trial for executing `main.py` is approximately 30 seconds under the aforementioned hardware configuration.


## Data Availability

The source dataset comes from:  

Severson, K.A., Attia, P.M., Jin, N., Perkins, N., Jiang, B., Yang, Z., Chen, M.H., Aykol, M., Herring, P.K., Fraggedakis, D., et al. (2019). Data-driven prediction of battery cycle life before capacity degradation. Nat. Energy 4, 383–391  

Weng A, Mohtat P, Attia P M, et al. Predicting the impact of formation protocols on battery lifetime immediately after manufacturing[J]. Joule, 2021, 5(11): 2971-2992.

Xu Y, Zong Y, Hippalgaonkar K. Machine learning-assisted cross-domain prediction of ionic conductivity in sodium and lithium-based superionic conductors using facile descriptors[J]. Journal of Physics Communications, 2020, 4(5): 055015.
