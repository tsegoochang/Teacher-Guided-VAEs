# TCSC Reproducibility Package

This package contains the code used to reproduce the teacher-guided latent VAE
certificate experiments.

The expected dataset layout is:

```text
code/cifar10/data
code/cifar100/data
code/tinyimage200/data/tiny-imagenet-200
```

## Fresh zero-to-smoke-test workflow

From a new Linux/GPU server, run:

```bash
cd neurIPS2026-code
bash run_from_zero_smoke_test.sh
```

This performs, in order:

```text
1. optional dataset migration
2. install/check requirements
3. prepare/download datasets
4. run all smoke tests
```

The smoke-test log is saved under:

```text
logs/from_zero_smoke_*.log
logs/latest_smoke_log.txt
```

## Dataset migration

If the datasets already exist somewhere on the server, migrate or symlink them
before downloading.

Copy mode:

```bash
cd neurIPS2026-code
DATASET_SRC=/path/to/existing/datasets COPY_MODE=copy bash migrate_datasets.sh
```

Symlink mode:

```bash
cd neurIPS2026-code
DATASET_SRC=/path/to/existing/datasets COPY_MODE=symlink bash migrate_datasets.sh
```

Then prepare/download any missing datasets:

```bash
python tools/prepare_datasets.py --datasets all
```

Supported source layouts include:

```text
/path/to/datasets/cifar-10-batches-py
/path/to/datasets/cifar10/cifar-10-batches-py
/path/to/datasets/cifar-100-python
/path/to/datasets/cifar100/cifar-100-python
/path/to/datasets/tiny-imagenet-200
/path/to/datasets/tinyimage200/tiny-imagenet-200
```

If `DATASET_SRC` is not set, migration is skipped and missing datasets are
downloaded by `tools/prepare_datasets.py`.

## Dependency installation

Run:

```bash
bash install_requirements.sh
```

The installer installs non-PyTorch dependencies from `requirements.txt` and
checks whether `torch` and `torchvision` are importable.

By default it does **not** reinstall PyTorch, because Colab/AutoDL/GPU servers
often already provide a CUDA-matched PyTorch stack. If PyTorch is missing and
you accept PyPI defaults, run:

```bash
INSTALL_TORCH=1 bash install_requirements.sh
```

For a specific CUDA version, install PyTorch manually from the official PyTorch
selector first, then run:

```bash
bash install_requirements.sh
```

## Smoke tests

Run all smoke tests:

```bash
bash run_all_smoke_tests.sh
```

Or run the full fresh workflow:

```bash
bash run_from_zero_smoke_test.sh
```

Smoke tests run shortened versions of:

```text
CIFAR-10 full / no-alignment / rescue
CIFAR-100 per-seed teacher-search smoke
CIFAR-100 baseline smoke using seed0 teacher
Tiny-ImageNet-200 fixed-T0 smoke
```

## Full experiments

Run all final experiments:

```bash
bash run_all_final_experiments.sh
```

For long GPU runs, use `tmux`:

```bash
tmux new -s tcsc_final
cd /path/to/neurIPS2026-code
bash run_all_final_experiments.sh 2>&1 | tee -a logs/final_run_$(date +%Y%m%d_%H%M%S).log
```

Detach safely with:

```text
Ctrl+b, then d
```

Reattach:

```bash
tmux attach -t tcsc_final
```

## Current paper-result interpretation notes

### CIFAR-100: per-seed teacher-search stress test

The recommended CIFAR-100 main protocol is now the per-seed teacher-search
protocol:

```text
seed0: search teacher0 -> full -> no-alignment -> rescue
seed1: search teacher1 -> full -> no-alignment -> rescue
seed2: search teacher2 -> full -> no-alignment -> rescue
```

This is run by:

```bash
bash code/cifar100/run_cifar100_perseed_teacher_3seed.sh
```

or as part of:

```bash
bash run_all_final_experiments.sh
```

In the latest result set, two CIFAR-100 seeds passed the strict empirical
teacher-feasibility filter. One seed failed the strict minimum-mass feasibility
criterion but still showed the same prevention--collapse--recovery certificate
pattern. This case should be reported as an **infeasible-teacher stress case**,
not silently pooled into a strict-feasible mean.

Important distinction:

```text
teacher feasibility = empirical teacher-quality control
certificate theorem = evaluated after a fixed nonconstant teacher is chosen
```

A `feasible=false` teacher can still be useful for a stress test if
full/no-alignment/rescue show the expected certificate pattern. Do not interpret
`feasible=false` as a theorem failure.

### CIFAR-100 fixed-teacher protocol

The older CIFAR-100 fixed-teacher sweep is still useful, but it should be
treated as a control experiment:

```text
one selected feasible teacher + multiple training seeds
```

It should not be mixed statistically with the per-seed teacher-search protocol.
In the paper, the fixed-teacher sweep is best placed in the appendix as a
training-dynamics control.

### Tiny-ImageNet-200 fixed-T0 reporting

For Tiny-ImageNet-200 fixed-T0 results, use the fixed-target certificate margin:

```text
G_tau^T0 = I(T0) - Align(T0, S_raw) - 0.1
```

Do not use a dynamic/current-teacher margin to judge the fixed-T0 runs. The
cached target `T0` is the certificate target.

### Baselines

CIFAR-100 baselines are used to show that standard VAE-style heuristics do not
naturally obtain the raw teacher-relative certificate. Post-hoc probe or
post-hoc teacher predictability is a secondary diagnostic and should not
replace the raw training-time certificate.

### Figures and paper layout

The NeurIPS main text should not include training curves. Use endpoint tables in
the main text and put trajectories in the appendix:

```text
main text:
  CIFAR-100 per-seed endpoint table
  Tiny-ImageNet-200 fixed-T0 endpoint table
  CIFAR-100 baseline endpoint table

appendix:
  CIFAR-100 per-seed curves
  Tiny-ImageNet-200 fixed-T0 curves
  CIFAR-100 fixed-teacher control
  CIFAR-10 sanity check
  infeasible-teacher stress-case details
```

## Rescue assets and copy behavior

Rescue stages copy teacher/checkpoint/cache assets into a rescue-assets
directory instead of using relative symlinks. This avoids broken symlinks on
Google Drive, network mounts, or moved result directories.

The copy helper also skips the harmless case where source and destination are
already the same file.

## Known fixed compatibility issues

This package includes the following fixes:

```text
1. CIFAR-10 LogisticRegression no longer uses multi_class='auto',
   which is incompatible with newer scikit-learn versions.

2. rescue asset copy uses real copies and skips same-file copies.

3. Tiny-ImageNet-200 smoke summary now looks for:
   full_fixedT0_noanchor_noleak/summary.json
   rather than the obsolete full_fixedT0_noanchor/summary.json.
```
