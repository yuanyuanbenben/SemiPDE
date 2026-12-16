# Real-data applications

## Code layout

```
invitro_cell/     PC-3 scratch assay: code, data, fitted results, figures
vhb/              VHB 4905 multi-rate viscoelasticity: code, fitted models,
                  results, figures
```

Each directory is self-contained.  The VHB finite-element solver and the
experimental data are obtained from the authors' public release; the paths and
commands are in `vhb/README.md`.

## Workflow

- Cell assay: see `invitro_cell/README.md`.
- VHB 4905: see `vhb/README.md`.

Both applications estimate an unknown nonparametric component jointly with a
small number of physical parameters.
