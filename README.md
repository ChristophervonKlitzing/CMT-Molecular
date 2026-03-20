# Learning Boltzmann Generators via Constrained Mass Transport

This repository contains the code to reproduce the experiments of our paper
[Learning Boltzmann Generators via Constrained Mass Transport](https://arxiv.org/abs/2510.18460)
(CMT) presented at ICLR 2026.

CMT constrains the KL between intermediate distributions, producing a sequence of intermediate "annealing" distributions. These intermediates have a constant overlap under KL, giving an approximate lower bound on the effective sample size between two successive intermediates. To additionally improve exploration and prevent mode collapse, we employ an entropy constraint, which artifically increases the temperature of intermediate distributions. We apply CMT with trust-region and entropy constraint to train Boltzmann generators of four molecular systems. Details can be found in our
[publication](https://arxiv.org/abs/2510.18460).

## Requirements

An environment with all dependencies can be installed in the following way:

```bash
conda env create -f environment.yaml
```

Since we use [weights and biases](https://wandb.ai/) to track experiments, you first need 
to login to your account:

```bash
wandb login
```

## Downloading ground truth datasets
To evaluate the trained Boltzmann generators, ground truth datasets are needed.
Ground truth datasets obtained from molecular dynamics simulations can be downloaded
from Zenodo as a zip archive: https://doi.org/10.5281/zenodo.18822445

Place the content of the `data` folder contained in the zip archive in `./annealed_bg/data/` (e.g., `./annealed_bg/data/aldp/300K_test.npy`).

By default, the TA-BG evaluation at 1200K (or 3000K on ELIL) relies on the 300 K validation dataset as a dummy dataset. To perform the correct TA-BG evaluation at 1200K with the appropriate data, download the 1200K dataset from Zenodo as a ZIP archive: https://doi.org/10.5281/zenodo.15526430

After downloading, extract and place the 1200K data into the `./annealed_bg/data/` directory. Then update the configuration by overwriting the `system.val_data` config to point to the 1200K dataset.

## Running the experiments
The experiments presented in our paper can be performed in the following way:

```bash
conda activate annealed_bg
cd annealed_bg/
python train.py -cd configs/paper/<system_name>/ -cn <config_name>
```

**Note on TA-BG:** TA-BG experiments are performed in two stages. First, a reverse KLD experiment
at elevated temperature needs to be performed (using, e.g.
`./configs/paper/aldp/rev_kld_1200K.yaml` or the 3000K version for ELIL tetrapeptide). The annealing is then performed in a
separate experiment, where the checkpoint from the pre-training is used (set
`config.training.checkpoint_path` to a checkpoint from the pre-training experiment).

## Model evaluation after training from checkpoint
A model can be evaluated after training as follows:
```
python train.py -m -cd configs/paper/<system_name>/ -cn <config_name> \
experiment.only_run_eval=True \
experiment.only_run_eval_include_sampling=True \
training.checkpoint_path="wandb/<checkpoint_file_path>" 
```

## Using AutoSlurm
This repository supports [AutoSlurm](https://github.com/aimat-lab/AutoSlurm), which provides automatic resuming. This feature is essential for larger systems that often require more time than the maximum job limit on GPU clusters. Using AutoSlurm is recommended for starting training runs on the larger molecular systems.
