# Spectral analysis of diffusion maps kernel ridge regression

## Description

This repository contains the MATLAB implementation used for the prediction
and spectral-analysis results in *Learning solution operator of nonlinear
dynamical systems using diffusion maps kernel ridge regression*. The two
examples included here are the Lorenz-63 system and the pitching--plunging
flat-plate system.

## Contents

```text
spec_dm_kernel_ridge_regression/
|-- external/npy-matlab/   NPY reader used for the flat-plate data
|-- hyperparams/           Frozen model hyperparameters
|-- reference/             Independent spectral-reference data
|-- results/               Generated numerical outputs
|-- src/                   Numerical routines
`-- test/
    |-- lorenz63/
    |   |-- run_validation.m
    |   |-- run_test.m
    |   `-- run_spectral_analysis.m
    `-- ppplate/
        |-- run_validation.m
        |-- run_test.m
        `-- run_spectral_analysis.m
```

The scripts create numerical outputs under `results/` and figures under
`pics/`. These generated directories are not part of the repository.

## Requirements

- MATLAB R2022a (9.12)
- Sufficient memory for the dense kernel matrices

This package was developed and tested with MATLAB R2022a (9.12) on 64-bit
Linux. Other MATLAB versions may work but have not been verified.

No MATLAB installation step is required. Each entry script adds `src/` and,
when needed, the bundled NPY reader to the MATLAB path for the duration of the
run.

## Data

The Lorenz-63 training, validation, and test trajectories are generated
deterministically by the code. The independent mpEDMD spectral reference is
included under `reference/lorenz63/`.

The pitching--plunging vorticity snapshots are available from
[Zenodo](https://doi.org/10.5281/zenodo.18081089). Download the files named

```text
omega_cube_phaseA_0_phaseH_<phase>.npy
```

to a local directory. At the beginning of each script under `test/ppplate/`,
set

```matlab
dataDirectory = "/path/to/the/npy/files";
```

The scripts read the raw NPY files directly; the data do not need to be copied
into this repository.

## Usage

Start MATLAB in the repository root and run one of the entry scripts. For
example,

```matlab
run("test/lorenz63/run_test.m")
run("test/lorenz63/run_spectral_analysis.m")
run("test/ppplate/run_test.m")
run("test/ppplate/run_spectral_analysis.m")
```

The user settings are at the beginning of each script.

### Lorenz-63

- `run_validation.m` validates `epsilon` and `lambda` for the selected
  training size and DM or RBF kernel. `trialID` selects one or more of the
  30 deterministic trials, and the output CSV contains one row per trial.
- `run_test.m` deterministically generates the fixed bank of 500 test
  trajectories and evaluates one or more of the 30 trials. The available
  models are KRR, Pan kEDMD, Kostic PCR, Kostic KRR, and Philipp kEDMD.
  Recursive and linear predictions are supported.
- `run_spectral_analysis.m` computes the spectral analysis using the saved
  hyperparameters for the selected kernel and training sizes. Set `M_list=[]`
  to evaluate every available training size, or provide selected values such
  as `M_list=[1000 2000 5000]`. For each trial, it also plots the spectral
  densities of the centered `x`, `y`, and `z` observables on
  `0 <= theta <= pi` against the fixed long-data mpEDMD reference.

### Pitching--plunging flat plate

- `run_validation.m` validates `epsilon` and `lambda` for the selected kernel.
  `allocationCase` selects one or more of the five data allocations, and the
  output CSV contains one row per allocation.
- `run_test.m` selects one of the five data allocations, one of the five
  kernel models, and recursive or linear prediction.
- `run_spectral_analysis.m` generates the eigenvalue, spectral-density, and
  physical-mode figures for allocation 1. `numberOfModesToDisplay` controls
  the number of mode shapes shown.

The test and spectral-analysis scripts load the supplied hyperparameters in
`hyperparams/lorenz63/` and `hyperparams/ppplate/`. These are the parameter
values used for the reported test and spectral-analysis results. For result
reproduction, we recommend running the test and spectral-analysis scripts
directly with these existing parameters. A separate validation run is optional
and may take some time; it is needed only when revalidating or changing
the model settings.

## External code

The NPY reader is from
[npy-matlab](https://github.com/kwikteam/npy-matlab) and retains its original
license under `external/npy-matlab/LICENSE`.
