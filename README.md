<h1 align="center">∇Mimic: Ultra-Efficient Humanoid Control<br>with Differentiable Simulation</h1>

<p align="center"><b>Humanoid motion tracking in minutes, learned from exact simulator gradients.</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.41654"><img alt="Paper" src="assets/badge_arxiv.svg" height="36"></a>
  <a href="https://sailab.ai/nablamimic/"><img alt="Project page" src="assets/badge_page.svg" height="36"></a>
  <a href="https://github.com/sailab-ai/NablaEngine"><img alt="NablaEngine" src="assets/badge_engine.svg" height="36"></a>
  <a href="LICENSE"><img alt="License" src="assets/badge_license.svg" height="36"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results_levels.gif">
    <img src="assets/results_levels_light.gif" width="880" alt="LAFAN1 full-clip return against training time for ∇Mimic, InstantTrack, SuperMimic and PPO, at four return levels: 0.721, 0.866, 0.890 and 0.938">
  </picture>
</p>

∇Mimic (NablaMimic) trains one policy that tracks every LAFAN1 clip on the Unitree G1 from exact simulator gradients.

## 📰 News

- **2026-12-02, 0.3.1:** NablaMimic now runs on ∇PO (NablaPO), our general library for policy learning through
  environment gradients: [project page](https://sailab.ai/nablapo/) · [code](https://github.com/sailab-ai/NablaPO).
  Same configurations and results.
- **2026-12-01, 0.3.0:** the code and configurations of the paper's second version; `configs/lafan1_tracking.toml` is the
  configuration of the results below.
- **2026-11-27:** the paper's second version on [arXiv](https://arxiv.org/abs/2610.41654).
- **2026-11-03, 0.2.0:** default recipe with an EMA actor and learning-rate warmup.
- **2026-10-31, 0.1.0:** first release; paper on arXiv (2026-10-30).

## ⚡ Under 5 minutes on one GPU, and you have a policy

<p align="center">
  <img src="assets/demo_4min.gif" width="744" alt="Four LAFAN1 motions tracked by a policy trained for 4 minutes">
</p>
<p align="center"><sub>4 minutes of training on one RTX PRO 6000. Blue: the reference.</sub></p>

## 🎯 Converged: on the reference

<p align="center">
  <img src="assets/demo_converged.gif" width="800" alt="∇Mimic after 83 minutes and PPO after 6 hours, each with the reference drawn on the robot and live tracking-error bars">
</p>
<p align="center"><sub>∇Mimic, 83 minutes, vs. PPO, 6 hours: after 30 s of dance, 5 cm off vs. 1.9 m.</sub></p>

## ✨ Highlights

- 🚀 **633× faster than PPO** on MuJoCo Warp (est.), 220× on NablaEngine: PPO's 6-hour return in 1.2 minutes.
- ⏱️ **41× faster than SuperMimic**: its reported 3-hour score (0.866) in 4.4 minutes.
- 📈 **+20% higher return** than PPO's plateau: 0.938 vs. 0.782.
- 🧍 **0 falls** on all 40 LAFAN1 clips at 5.3 minutes, every seed.
- 🧮 **Exact gradients, no world-model gradients**, on one GPU with [NablaEngine](https://github.com/sailab-ai/NablaEngine) or MuJoCo Warp.

<sub>LAFAN1, 40 clips, one RTX PRO 6000. Reproduced with this release (3 seeds): 0.721 / 0.866 / 0.890 in 1.5 / 4.4 / 8.5
minutes, plateau 0.937. Details on the [project page](https://sailab.ai/nablamimic/).</sub>

📄 [Paper](https://arxiv.org/abs/2610.41654) · 🌐 [Project page](https://sailab.ai/nablamimic/) · ⚙️ [NablaEngine](https://github.com/sailab-ai/NablaEngine)

## 🛠️ Installation

Linux x86_64, an NVIDIA GPU with a CUDA 12 driver, Python 3.12, and the `nvcc` of a CUDA 12.x toolkit (12.8 or newer
for Blackwell GPUs) for NablaEngine's one-time build.

```bash
git clone https://github.com/sailab-ai/NablaMimic && cd NablaMimic
bash scripts/setup_env.sh      # .venv: pinned nablapo + NablaEngine, patched MuJoCo Warp, Menagerie's G1
source .venv/bin/activate
```

Details: [docs/installation.md](docs/installation.md).

## 🏋️ Training and evaluation

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
bash scripts/download_lafan1.sh && export LAFAN1_G1_DIR=$PWD/data/lafan1_g1    # LAFAN1 (CC BY-NC-ND 4.0)
nablapo-train configs/lafan1_tracking.toml --out runs/lafan1_s0 --set run.seed=0    # the results above
# the paper's v2 configuration: configs/paper/nablamimic_arxiv_v2/lafan1_tracking.toml
nablapo-eval runs/lafan1_s0 --protocol lafan1_nominal_origin
```

## 📚 Documentation

[docs/README.md](docs/README.md).

## 📝 Citation

```bibtex
@article{lu2026nablamimic,
  title   = {$\nabla$Mimic: Ultra-Efficient Humanoid Control with Differentiable Simulation},
  author  = {Lu, Weyl and Chen, Yubei},
  journal = {arXiv preprint arXiv:2610.41654},
  year    = {2026}
}
```

## 📄 License

Apache License 2.0 (`LICENSE`, `NOTICE`); third-party code, models and data: `THIRD_PARTY_NOTICES.md`.
