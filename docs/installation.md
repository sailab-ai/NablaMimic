# Installation

The code is the `nablapo` library (pinned: 0.1.0, from PyPI); this repository holds the ∇Mimic configurations, the
data scripts, the documentation and the results.

## Full environment (training)

Linux x86_64, an NVIDIA GPU with a CUDA 12 driver, Python 3.12, git, and the `nvcc` of a CUDA 12.x toolkit (12.8 or
newer for Blackwell GPUs) with a host C++ compiler for NablaEngine's one-time build of its CUDA library.

```bash
bash scripts/setup_env.sh [VENV]      # default .venv
source .venv/bin/activate
```

The script installs the tested versions of `requirements-lock.txt` (with `nablapo==0.1.0` and `nablaengine==1.0.5`),
the CUDA 12 build of `warp-lang`, the patched MuJoCo Warp (`nablapo-setup-warp`) and MuJoCo Menagerie's Unitree G1
(`scripts/setup_menagerie.sh`, into `$MENAGERIE_DIR` or the data directory).

## Packages only

```bash
pip install "nablapo[jax,cuda,engine,warp]==0.1.0"   # or, from a checkout: pip install ".[jax,cuda,engine,warp]"
nablapo-setup-warp                                    # the patched MuJoCo Warp of the evaluation protocols
```

`pip install nablapo` alone is the NumPy policy loader (`nablapo.policy.load`). The extras are listed in nablapo's
`docs/installation.md`.

## Patched NablaEngine (optional)

```bash
bash scripts/setup_nablaengine.sh [DEST] [--no-install]   # DEST default third_party/NablaEngine
```

The script replaces the engine in the active environment with NablaEngine 1.0.5 plus the patches in
`patches/nablaengine/` (the forest engine's contacts computed as MuJoCo C 3.17 computes them; each patch file starts
with a description of what it changes and its switches). `pip install --no-deps nablaengine==1.0.5` restores the wheel. The published results use the unpatched engine.

With patch `0003`, `DK_FP64=1` builds the forest engine in double precision, and its JAX FFI then takes and returns
float64 arrays. JAX makes float64 arrays only with its 64-bit mode on, so a `DK_FP64=1` process must call
`jax.config.update("jax_enable_x64", True)` (or set `JAX_ENABLE_X64=1`) before it creates any input for the engine;
without it the engine stops with `qpos must be float64 ..., got float32`.

## Configurations

`configs/` holds one-line configs whose `base` is the config nablapo ships under the same path
(`nablapo:<path>`); keys added to such a file and `--set` override the shipped values, and a run records the resolved
configuration (`config.resolved.toml`). The shipped configs can also be run directly:

```bash
export LAFAN1_G1_DIR=/path/to/lafan1_g1 MENAGERIE_DIR=/path/to/mujoco_menagerie XLA_PYTHON_CLIENT_PREALLOCATE=false
nablapo-train configs/paper/nablamimic_arxiv_v2/lafan1_tracking.toml --out runs/lafan1_s0 --set run.seed=0
# the same: nablapo-train nablapo:paper/nablamimic_arxiv_v2/lafan1_tracking.toml --out runs/lafan1_s0 --set run.seed=0
nablapo-eval runs/lafan1_s0                                   # the run's [eval] protocol (lafan1_nominal_v1)
nablapo-eval runs/lafan1_s0 --protocol lafan1_nominal_origin  # the velocity at the body origin
```

Technique blocks and protocols resolve from nablapo's shipped configs unless `$NABLAPO_CONFIGS` names another configs
directory. Options, technique blocks, the learner, samplers, evaluation and the policy format are documented in
nablapo's `docs/`.

## Data

Datasets are never part of the repository or the package; the scripts fetch them from their sources at pinned
revisions and check them by sha256.

| Data | Used by | Script |
|---|---|---|
| LAFAN1 G1 retargets (CC BY-NC-ND 4.0, non-commercial) | tracking | `scripts/download_lafan1.sh [DIR]`, then `export LAFAN1_G1_DIR=DIR` |
| MuJoCo Menagerie `unitree_g1` | tracking | `scripts/setup_menagerie.sh [DEST]` |

`$NABLAPO_DATA` sets the data directory (default `${XDG_CACHE_HOME:-~/.cache}/nablapo`); processed clips are cached
there. Run outputs go to `--out`.

## GPU memory

Set `XLA_PYTHON_CLIENT_PREALLOCATE=false`. The LAFAN1 configs use about 40 GB of GPU memory (measured on the v2 config; tested on H100 and
RTX PRO 6000); on a smaller GPU lower `learner.collector.envs` / `learner.collector.replay_steps` (the replay) and
`learner.num_envs` (BPTT windows per update). Results in `docs/results/` use the configs as they are.
