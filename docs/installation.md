# Installation

## Full environment (training)

Linux x86_64, an NVIDIA GPU with a CUDA 12 driver, Python 3.12, git, and the `nvcc` of a CUDA 12.x toolkit (12.8 or
newer for Blackwell GPUs) with a host C++ compiler for NablaEngine's one-time build of its CUDA library.

```bash
bash scripts/setup_env.sh [VENV]      # default .venv
source .venv/bin/activate
```

The script installs the tested versions of `requirements-lock.txt`, the CUDA 12 build of `warp-lang`, the patched
MuJoCo Warp (`scripts/setup_mujoco_warp.sh`, `patches/mujoco_warp/`), MuJoCo Menagerie's Unitree G1
(`scripts/setup_menagerie.sh`, into `$MENAGERIE_DIR` or the data directory), NablaEngine at the tested revision
(1.0.5) and this package (editable). `ENGINE_SPEC=` (empty) skips NablaEngine (MuJoCo Warp only).

## Package only

```bash
pip install nablamimic                 # the policy loader: NumPy only
pip install "nablamimic[jax,cuda]"     # plus JAX; add engine, warp, data as needed
```

| Extra | What |
|---|---|
| `jax` | JAX, optax, MuJoCo and MJX at the tested versions |
| `cuda` | the CUDA 12 build of JAX |
| `engine` | NablaEngine at the tested revision (1.0.5) |
| `warp` | `warp-lang` (plus the patched MuJoCo Warp tree: `nablamimic-setup-warp [DEST]`, the same as `scripts/setup_mujoco_warp.sh`) |
| `data` | the Hugging Face client of the download scripts |
| `checks` | pytest and ruff |

## Use from another repository

The wheel carries the repository's `configs/` (technique blocks, evaluation protocols, paper configs and
their `MANIFEST.toml`) as `nablamimic/configs` and the MuJoCo Warp patches as `nablamimic/patches/mujoco_warp`, so an
installed nablamimic needs no checkout. A paper repository pins the library and either runs a shipped config by reference
or keeps a one-line config whose `base` points at it (further keys of that file and `--set` override the shipped
values):

```bash
pip install "nablamimic[jax,cuda,engine,warp] @ git+https://github.com/sailab-ai/NablaMimic.git@<tag>"
nablamimic-setup-warp        # the patched MuJoCo Warp of the evaluation protocols, into <data dir>/mujoco_warp
export LAFAN1_G1_DIR=/path/to/lafan1_g1 MENAGERIE_DIR=/path/to/mujoco_menagerie XLA_PYTHON_CLIENT_PREALLOCATE=false

echo 'base = "nablamimic:paper/nablamimic_arxiv_v2/lafan1_tracking.toml"' > lafan1_tracking.toml
nablamimic-train lafan1_tracking.toml --out runs/lafan1_s0 --set run.seed=0
# or without a file: nablamimic-train nablamimic:paper/nablamimic_arxiv_v2/lafan1_tracking.toml --out runs/lafan1_s0
nablamimic-eval runs/lafan1_s0                                   # the run's [eval] protocol (lafan1_nominal_v1)
nablamimic-eval runs/lafan1_s0 --protocol lafan1_nominal_origin  # the velocity at the body origin
```

`nablamimic:<path>` is `<path>` under the shipped configs (`configs/` of a source checkout, else `nablamimic/configs` of the
wheel). Technique blocks and protocols named in a config resolve from the shipped configs unless a `MANIFEST.toml`
above the config or `$NABLAMIMIC_CONFIGS` names another configs directory. Data are read only from the locations below
(`task.data_dir` or `$LAFAN1_G1_DIR`, `$MENAGERIE_DIR`, `$NABLAMIMIC_DATA`); the download scripts and
their sha256 lists can be copied into the paper repository.

## Data

Datasets are never part of the repository or the package; the scripts fetch them from their sources at pinned
revisions and check them by sha256.

| Data | Used by | Script |
|---|---|---|
| LAFAN1 G1 retargets (CC BY-NC-ND 4.0, non-commercial) | tracking | `scripts/download_lafan1.sh [DIR]`, then `export LAFAN1_G1_DIR=DIR` |
| MuJoCo Menagerie `unitree_g1` | tracking | `scripts/setup_menagerie.sh [DEST]` |

`$NABLAMIMIC_DATA` sets the data directory (default `${XDG_CACHE_HOME:-~/.cache}/nablamimic`); processed clips are cached
there. Run outputs go to `--out`.

## GPU memory

Set `XLA_PYTHON_CLIENT_PREALLOCATE=false`. The LAFAN1 configs use about 40 GB of GPU memory (measured on the v2 config; tested on H100 and
RTX PRO 6000); on a smaller GPU lower `learner.collector.envs` / `learner.collector.replay_steps` (the replay) and
`learner.num_envs` (BPTT windows per update). Results in `docs/results/` use the configs as they are.
