# Eikos: Seeing the Unseen

Calibrated, active partial-observation classification on Fashion-MNIST, written in NumPy with hand-written backpropagation.

---

*"Yes, very safe. 50/50."*

*"50/50? What, like 50% we live, 50% we die?"*

*"Yes. That's why we drive through night, it's much safer."*

*"How much safer?"*

*"50/50."*

— *War Dogs*

---

## What is used, and for what

- **The math** (models, backprop, training, metrics) uses only NumPy and the Python standard library. tqdm draws progress bars. tensorboardX optionally logs curves.
- **Figures** use marimo, matplotlib, pillow, plotly and tensorboard. They only draw numbers the code above already saved.
- **Tests** use pytest. PyTorch appears only in `tests/test_against_torch.py`, to cross-check the hand-written gradients.

## Setup

Python 3.11.5.

```bash
conda create -n fmnist python=3.11.5
conda activate fmnist
pip install -r requirements.txt -r requirements-viz.txt -r requirements-dev.txt
python scripts/download_data.py
```

## Reproduce

```bash
pytest                                        # every check
python src/train.py --config configs/<name>.json --seed 0
marimo run notebooks/<name>.py                # figures
```

Saved figures are already in `figures/`. The report is in `report/`.

## Layout

| Folder | Holds |
| --- | --- |
| `src/` | The model, training and evaluation code |
| `tests/` | One test file per source file |
| `configs/` | One config per experiment |
| `runs/` | One folder per model and seed: config, log, weights, logits |
| `notebooks/` | marimo notebooks that draw the figures |
| `figures/` | The figures in the report |
| `report/` | The technical report |
