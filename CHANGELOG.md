# Changelog

All notable changes to this project are listed here. The project follows semantic versioning on 0.x.

## Unreleased

- Optional patched NablaEngine: `scripts/setup_nablaengine.sh` applies `patches/nablaengine/` to NablaEngine 1.0.5
  and installs it in place of the wheel. `0001`: the forest engine's plane-cylinder, capsule-box, sphere-capsule and
  plane-capsule contacts as MuJoCo C 3.17.
- Patched NablaEngine `0002`: the forest engine's convex pairs as MuJoCo C 3.17 (alignment tolerances, the depth of a
  single clipped point, the mesh hill-climb start, `gjkIntersect` and EPA).
- Patched NablaEngine `0003`: double-precision options, off by default: `DK_CCD_DOUBLE=1` (convex pairs in double in
  the forward) and `DK_FP64=1` (the whole forest engine in double, JAX FFI in float64); `DK_NVCC_EXTRA` nvcc flags.

## 0.3.1

The code moves to the `nablapo` library: this repository now pins `nablapo==0.1.0` (PyPI) and holds the ∇Mimic
configurations, the data scripts, the documentation and the results. No change in what is trained or evaluated.

- `configs/` are one-line references to the configs nablapo 0.1.0 ships (`base = "nablapo:paper/..."`), identical to
  those of 0.3.0 (the technique blocks, evaluation protocols and `MANIFEST.toml` ship in nablapo).
- Commands: `nablapo-train`, `nablapo-eval`, `nablapo-export-policy`, `nablapo-setup-warp`; environment variables
  `$NABLAPO_DATA`, `$NABLAPO_CONFIGS`; policies load with `nablapo.policy.load`.
- NablaEngine 1.0.5 from PyPI (`nablaengine==1.0.5`, the release commit `8050a65`).

## 0.3.0

Matches ∇Mimic, arXiv 2610.41654 version 2.

- The final LAFAN1 tracking configuration of arXiv v2, `configs/paper/nablamimic_arxiv_v2/lafan1_tracking.toml`: the
  v1 learner with a Polyak-averaged actor, Muon on the actor's hidden matrices, muP / SiLU / LayerNorm networks with
  bf16 matrix products, 2048 windows per update with action noise 0.1, the applied action in the observation, domain
  randomisation, an early policy learning-rate boost, a held then cosine schedule with a late drop, and
  evaluation-guided resets; and the earlier recipe of v2, `lafan1_residual_ema_w100.toml`. The arXiv v1
  configurations and ablations stay under `configs/paper/nablamimic_arxiv_v1/`.
- Technique blocks (`configs/tech/`) for every configuration, approved in `configs/MANIFEST.toml`; configs are
  composed from them, with `[tech.<name>]` overrides and the resolved record of every run (`config.resolved.toml`,
  `config.json`).
- The evaluation protocol `lafan1_nominal_origin` (returns scored with the reference velocity at the body origin) next
  to `lafan1_nominal_v1`; evaluation inside training with the actor average.
- Training physics: NablaEngine 1.0.5 (`task.physics = "engine"`, `task.engine` = `tree` for the published runs) or
  the patched MuJoCo Warp (`"warp"`); `nablamimic-setup-warp` installs the patched MuJoCo Warp from the patches the
  package ships.
- A Python package with the configs and patches as package data: `nablamimic-train`, `nablamimic-eval`,
  `nablamimic-export-policy`, `nablamimic-setup-warp`; shipped configs by reference (`nablamimic:<path>`).
- Released-policy format (`actor.npz`, `policy_spec.json`) and the NumPy loader `nablamimic.policy`.
- Reproductions with provenance in `docs/results/lafan1_v1/` and `docs/results/lafan1_v2/`, checked against the
  papers' curves in `docs/results/reference/`.
