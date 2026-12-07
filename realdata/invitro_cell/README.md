# In-vitro cell culture assay

## Code layout

```
semipde/              shared implementation
scripts/              realdata_cell.py, realdata_ci.py, realdata_mechanism.py
realdata/realdata1/   traindata.npy, testdata.npy and the raw xlsx supplements
runs/realdata_cell/   fitted results (JSON) and *_ours_model.pt
figures/              fitted mechanism figure
```

## Workflow

From this directory:

```bash
python -I scripts/realdata_cell.py --variant linear
python -I scripts/realdata_cell.py --variant porous
python -I scripts/realdata_ci.py --variant linear
python -I scripts/realdata_ci.py --variant porous
python -I scripts/realdata_mechanism.py --out figures/realdata1_nonpart_ours.png
```

`realdata_cell.py` writes `runs/realdata_cell/<variant>.json` and the fitted
network `<variant>_ours_model.pt`; `realdata_ci.py` computes the Wald interval
for the diffusivity; `realdata_mechanism.py` evaluates and plots the fitted
mechanism.
