# Multi-rate viscoelasticity of VHB 4905

## Code layout

```
scripts/                 data audit, run-tree setup, calibration, five-rate
                         evaluation and plotting
results/nn3/             adopted model: metrics, theta.npy, nn_config.json,
                         interp_neq/, per-rate curves
results/nn2/             two-branch network
results/zener3/, zener2/ Zener baselines (same metric and curve format)
results/released/        uncalibrated released values, evaluated
results/comparison.csv   per-rate force/displacement errors for all models
results/viscosity_parameters.csv  explicit eta_b for the adopted model
results/effective_parameter_audit.json, legacy_equivalence.json
results/figures/         paper figures
```

`theta.npy` holds the network weights; `nn_config.json` holds the architecture,
the Zener base and the node scales needed to rebuild the interpolated values.

## Workflow

The finite-element solver and experimental data are not redistributed here.
Download DAVIS 1.0.0 from Zenodo, build the `platewithhole` variant with
deal.II 9.6, then from this directory:

```bash
python -I scripts/prepare_author_run.py \
    --source <path/to/davis-viscoelasticity-1.0.0> --dest runs/author_tree

FIT3=runs/author_tree/fe_solver/input/fit3
python -I scripts/setup_fit_tree.py --tree runs/author_tree --fit-dir "$FIT3"
python -I scripts/setup_hybrid_interp.py --tree runs/author_tree \
    --fit-dir "$FIT3" --eq-scale 0.25
python -I scripts/setup_extra_branch.py --fit-dir "$FIT3" \
    --nbranches 3 --mu 0.03 --c 0.292

# Zener baseline and warm start
python -I scripts/fit_vhb.py --mode neq --model zener --tree runs/author_tree \
    --fit-dir "$FIT3" --iters 40 --jobs 3 --nbranches 3 \
    --init-zener 0.0374449422,0.071747,0.03,0.0249168939,1.1152242261,0.292 \
    --out results/fit_zener3

# three-branch neural model
python -I scripts/fit_vhb.py --mode neq --model nn --tree runs/author_tree \
    --fit-dir "$FIT3" --iters 60 --jobs 3 --nbranches 3 --max-rel-step 5 \
    --nn-width 8 --nn-val-rate ldot3p75 --nn-val-every 1 --nn-patience 8 \
    --init-zener 0.005001,0.285059,0.051517,0.017075,5.16036,0.072203 \
    --out results/fit_nn3

# five-rate evaluation and curves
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
