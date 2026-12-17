# Failure Modes of Test-Time Adaptation under Directional Label Noise

Undergraduate Project, Department of Electronic Engineering, National Changhua University of Education
Author: Wei-Hsun Hung · Advisor: Meng-Chou Chang

📄 [Report (PDF, in Chinese)](docs/report_zh.pdf) · 🖼️ [English poster](docs/poster_en.pdf) · 🖼️ [Chinese poster](docs/poster_zh.pdf) · 🌐 [中文說明](README.md)

---

## Abstract

Test-time adaptation (TTA) updates a deployed model with unlabeled field data, but almost all existing work assumes the source model was trained on clean labels. We test this assumption with ResNet-18 on CIFAR-10/100-C (about 60 source models, over 10,000 evaluations) and find a two-layer structure:

1. **Whether TTA fails** is decided by the flip rate of a single class boundary (the threshold lies between 30% and 37.5%).
2. **How badly it fails** is decided by whether the noise is non-reciprocal (one-way).

Only 8% overall noise, concentrated on two boundaries at 40% each, makes TENT 7.23 pp worse than BN-Adapt on clean images. On asym30 at severity 5, where TENT loses 5.16 pp, taking the adaptation signal from feature-space class prototypes instead of the classifier output gives +2.86 pp.

<p align="center"><img src="docs/figures/failure_mode_schematic.png" width="720"><br>
<sub>Failure mode: directional noise shifts the decision boundary and TENT pushes it further the same way (schematic, not data).</sub></p>

## Main results

**Layer 1 — whether.** On clean images, every condition with a 30% single-boundary flip rate holds, and every condition at ≥ 37.5% fails, regardless of the overall noise rate.

<p align="center"><img src="docs/figures/layer1_threshold.png" width="620"></p>

**Layer 2 — how badly.** At the same 40% flip rate, non-reciprocal (A→B) noise hurts more than reciprocal (A↔B) noise: 2.2× at severity 5 and 10.6× on clean images.

<p align="center"><img src="docs/figures/layer2_en.png" width="440"></p>

**Mechanism and fix.** Cancelling the boundary shift with an oracle logit offset lets TENT beat the baseline by 3.14 pp (an upper bound that needs target labels). Taking the signal from feature-space class prototypes reaches +2.86 pp without labels. All four signals taken from the classifier output are worse than the baseline.

<p align="center">
<img src="docs/figures/causal_en.png" width="400">
<img src="docs/figures/signals_en.png" width="400"></p>

<sub>Unless noted: CIFAR-10 asym30 (non-reciprocal, 30% per class), severity 5, mean over 15 corruptions × 3 seeds; error bars are ±1 SD.</sub>

## Setup

| Item | Details |
| :-- | :-- |
| Data | CIFAR-10 / 100 and CIFAR-10-C / 100-C (15 corruptions, severity 0–5) |
| Label noise | non-reciprocal (A→B), reciprocal (A↔B), CIFAR-100 sink (10–50% per class); symmetric 30%; instance-dependent; real labels (CIFAR-N) |
| Model | ResNet-18 (32×32 variant), 40 epochs, mostly 3 seeds per condition |
| Methods | BN-Adapt, TENT, entropy filtering (EATA-style), confidence weighting, class prototypes |
| Metric | reversal = Acc(TENT) − Acc(BN-Adapt) in percentage points; negative means TTA hurts |

## Repository layout

```
src/         adapters (unified Adapter interface), data and noise generation,
             models, metrics, result schema, determinism utilities
scripts/     01_train_source.py, 02_eval_cifar_c.py, figures/make_charts.py
results/     raw evaluation records (JSONL, one evaluation per line)
tests/       pytest unit tests
docs/        report, posters, figures
```

## Usage

```bash
pip install -r requirements.txt
pytest                                   # unit tests, no dataset download needed

python scripts/01_train_source.py --smoke
python scripts/02_eval_cifar_c.py --smoke --ckpt <checkpoint from the previous step>

python scripts/01_train_source.py --dataset cifar10 --run ce-noisy-50k \
    --noise-type asym --noise-rate 0.30 --seed 2026
python scripts/02_eval_cifar_c.py --ckpt <checkpoint> --dataset cifar10 \
    --cifar-c-root <CIFAR-10-C dir> --methods none bn_adapt tent
```

CIFAR-10/100 are downloaded by torchvision; download CIFAR-10-C / 100-C separately (Hendrycks & Dietterich, 2019). Every result record includes `pass_rate`, `n_steps` and `skipped_batches`, which expose entropy filters that silently skip every update.

## Result data

`results/` holds the raw evaluation records behind the report. Every number in the report and posters can be recomputed from them; for example, reversal is the `acc` difference between `tent` and `bn_adapt` for the same (seed, corruption, severity).

## Limitations

All results come from one training setting (ResNet-18, 40 epochs). The oracle offset uses labels and is only an upper bound.

## License and citation

Code is released under the [MIT License](LICENSE). The report, posters and figures are © the author. See [CITATION.cff](CITATION.cff) for citation.
