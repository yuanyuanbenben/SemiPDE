# In-vitro cell culture assay

## Code layout

```
semipde/              shared implementation
scripts/              realdata_cell.py, realdata_ci.py, realdata_mechanism.py,
                      plot_cell_paper.py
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
CELL_RUNS=runs/realdata_cell CELL_OUT=figures \
    python -I scripts/plot_cell_paper.py
```

`realdata_cell.py` writes `runs/realdata_cell/<variant>.json` and the fitted
network `<variant>_ours_model.pt`; `realdata_ci.py` computes the Wald interval
for the diffusivity; `plot_cell_paper.py` writes the paper figures (mechanism,
density evolution and the combined two-panel figure) into `figures/`.
