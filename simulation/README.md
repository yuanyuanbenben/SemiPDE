# Simulation experiments

## Code layout

```
code/
  semipde/            shared implementation: config, grids, operators,
                      networks, data, model, training, inference, baselines,
                      cascading, metrics, cases, study
  scripts/            exp_study.py, exp_example2.py, run_study.sh,
                      run_example2.sh
results/
  estimate.summary.json      estimation study aggregate
  inference.summary.json     interval and coverage study aggregate
  calibration.summary.json   noise-scale calibration aggregate
  ablation.summary.json      design and identifiability ablation aggregate
  baseline_M8/*.table.txt    estimation tables, f != 0
  zero_f_M8/*.table.txt      estimation tables, f = 0
  coverage/                  coverage tables, coverage CSVs and per-repetition rows
figures/                     simulation figures
```

Case keys are `rd`, `burg`, `advz` and `np`.

## Workflow

From this directory:

```bash
# estimation
bash code/scripts/run_study.sh 8 estimate --case rd   --repeats 50 --epochs 200
bash code/scripts/run_study.sh 8 estimate --case burg --repeats 50 --epochs 200
bash code/scripts/run_study.sh 8 estimate --case advz --repeats 50 --epochs 200
bash code/scripts/run_study.sh 8 estimate --case np   --repeats 50 --epochs 200

# interval / coverage study
bash code/scripts/run_study.sh 8 inference --case rd --repeats 50 --epochs 200

# f = 0 experiment
OUT_DIR=runs/zero_f_rd bash code/scripts/run_study.sh 8 estimate \
    --case rd --true-f zero --repeats 50 --epochs 200
```

A single shard can be run directly:

```bash
python -I code/scripts/exp_study.py estimate --case advz \
    --repeats 50 --epochs 200 --shard 0 --shards 1 --out /tmp/advz.jsonl
```

`run_study.sh` writes one JSONL per shard under `runs/<case>/` and aggregates
them when all shards finish.  Set `OUT_DIR` to keep different grids apart.
