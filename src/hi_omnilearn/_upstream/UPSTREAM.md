# Vendored upstream code

The files in this folder are copied from OmniLearn by V. Mikuni and B. Nachman.
They are **not** the thesis team's work. Do not edit them: heavy-ion changes
belong in the rest of `hi_omnilearn` (see `style.py` for how the plot style is
extended without touching `plot_utils.py`).

- Source: https://github.com/ViniciusMikuni/OmniLearn
- Copied from: commit `ff911ea` of this repository (2026-04-06), the last commit
  before the thesis team's work. `PET.py`, `layers.py` and `plot_utils.py` are
  identical there to the last upstream commit `6e55210` (2025-03-05).
- Paper: V. Mikuni and B. Nachman, "OmniLearn: A Method to Simultaneously
  Facilitate All Jet Physics Tasks", arXiv:2404.16091 (2024).

## Files

| File here       | Source at `ff911ea`      | Changes                                              |
|-----------------|--------------------------|------------------------------------------------------|
| `PET.py`        | `scripts/PET.py`         | `from layers import` → `from .layers import`         |
| `layers.py`     | `scripts/layers.py`      | none                                                 |
| `plot_utils.py` | `scripts/plot_utils.py`  | none                                                 |
| `utils.py`      | `scripts/utils.py`       | only `setup_gpus`, `get_model_name`, `load_pickle` and the base `DataLoader` are kept (lines 1–44 and 66–234); the `horovod` import is moved inside `setup_gpus`, so that validation runs without Horovod |

## Licence

No licence is specified in the upstream repository. The code is used for
academic research with citation, as requested in the upstream README.

Permission / licence requested from the author on: <date> — status: <pending>.
Do not redistribute this folder outside this project until this is resolved.

## Updating

To take upstream fixes: copy the files again from a newer upstream commit,
re-apply the changes listed in the table, and update the commit above.
