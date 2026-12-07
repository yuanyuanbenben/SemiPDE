# Materials for "Deep Semiparametric Partial Differential Equation Models"

## Code layout

```
simulation/
  code/semipde/              shared implementation: cases, data, model, training,
                             inference, baselines, study driver
  code/scripts/              exp_study.py, exp_example2.py, run_study.sh,
                             run_example2.sh
  results/                   estimation tables, coverage tables and summary JSON
  figures/                   simulation figures

realdata/
  invitro_cell/
    semipde/                 shared implementation (self-contained copy)
    scripts/                 realdata_cell.py, realdata_ci.py,
                             realdata_mechanism.py
    realdata/realdata1/      preprocessed traindata.npy / testdata.npy and the
                             raw xlsx supplements
    runs/realdata_cell/      fitted JSON files and *_ours_model.pt
    figures/                 cell-mechanism figure
  vhb/
    scripts/                 data audit, run-tree setup, calibration,
                             five-rate evaluation and plotting
    results/                 fitted models, curves, metrics, explicit eta and
                             equivalence audit
    figures/                 VHB figures
```

## Workflow

Requires Python 3 with `numpy`, `scipy`, `torch` and `matplotlib`
(`requirements.txt`).  Set the five thread variables to 1 before importing
torch on a shared machine.

### Simulation

From `simulation/`:

```bash
bash code/scripts/run_study.sh 8 estimate --case rd --repeats 50 --epochs 200
bash code/scripts/run_study.sh 8 estimate --case burg --repeats 50 --epochs 200
bash code/scripts/run_study.sh 8 estimate --case advz --repeats 50 --epochs 200
bash code/scripts/run_study.sh 8 estimate --case np   --repeats 50 --epochs 200

bash code/scripts/run_study.sh 8 inference --case rd --repeats 50 --epochs 200

OUT_DIR=runs/zero_f_rd bash code/scripts/run_study.sh 8 estimate \
    --case rd --true-f zero --repeats 50 --epochs 200
```

`run_study.sh` writes one JSONL per shard under `runs/<case>/` and aggregates
them when all shards finish.  Set `OUT_DIR` to keep different grids apart.

### Cell assay

From `realdata/invitro_cell/`:

```bash
python -I scripts/realdata_cell.py --variant linear
python -I scripts/realdata_cell.py --variant porous
python -I scripts/realdata_ci.py --variant linear
python -I scripts/realdata_ci.py --variant porous
python -I scripts/realdata_mechanism.py --out figures/realdata1_nonpart_ours.png
```

### VHB 4905

Download the experimental data and DAVIS 1.0.0 from the links in
`realdata/vhb/README.md`, build the `platewithhole` variant with deal.II 9.6,
then from `realdata/vhb/`:

```bash
python -I scripts/prepare_author_run.py \
    --source <path/to/davis-viscoelasticity-1.0.0> --dest runs/author_tree

FIT3=runs/author_tree/fe_solver/input/fit3
python -I scripts/setup_fit_tree.py --tree runs/author_tree --fit-dir "$FIT3"
python -I scripts/setup_hybrid_interp.py --tree runs/author_tree \
    --fit-dir "$FIT3" --eq-scale 0.25
python -I scripts/setup_extra_branch.py --fit-dir "$FIT3" \
    --nbranches 3 --mu 0.03 --c 0.292

python -I scripts/fit_vhb.py --mode neq --model zener --tree runs/author_tree \
    --fit-dir "$FIT3" --iters 40 --jobs 3 --nbranches 3 \
    --init-zener 0.0374449422,0.071747,0.03,0.0249168939,1.1152242261,0.292 \
    --out results/fit_zener3

python -I scripts/fit_vhb.py --mode neq --model nn --tree runs/author_tree \
    --fit-dir "$FIT3" --iters 60 --jobs 3 --nbranches 3 --max-rel-step 5 \
    --nn-width 8 --nn-val-rate ldot3p75 --nn-val-every 1 --nn-patience 8 \
    --init-zener 0.005001,0.285059,0.051517,0.017075,5.16036,0.072203 \
    --out results/fit_nn3

RATES="ldot0p15 ldot1p5 ldot3p75 ldot7p5 ldot15p0"
python -I scripts/fit_vhb.py --mode neq --model nn --tree runs/author_tree \
    --fit-dir "$FIT3" --iters 0 --jobs 5 --nbranches 3 \
    --experiments $RATES --init-nn results/fit_nn3/theta.npy \
    --out results/eval_nn3
for r in $RATES; do
  python -I scripts/collect_eval.py --input runs/author_tree/calibration/input \
      --fit-dir "$FIT3" --rate "$r" --out "results/eval_nn3/curves_$r.npz"
done

python -I scripts/fit_vhb.py --mode neq --model zener --tree runs/author_tree \
    --fit-dir "$FIT3" --iters 0 --jobs 5 --nbranches 3 \
    --experiments $RATES \
    --init-zener 0.005001,0.285059,0.051517,0.017075,5.16036,0.072203 \
    --out results/eval_zener3
for r in $RATES; do
  python -I scripts/collect_eval.py --input runs/author_tree/calibration/input \
      --fit-dir "$FIT3" --rate "$r" --out "results/eval_zener3/curves_$r.npz"
done

python -I scripts/per_rate_cost.py \
    --eval results/eval_nn3 results/eval_zener3 --out results/per_rate_cost.json
python -I scripts/plot_comparison.py \
    --series "SemiPDE:results/eval_nn3" --series "Zener:results/eval_zener3" \
    --rates $RATES --out results/figures
python -I scripts/plot_functions.py \
    --spline results/fit_nn3/interp_neq --zener results/fit_zener3/interp_neq \
    --primary-label "SemiPDE" --out results/figures
```
