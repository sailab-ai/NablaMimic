# Third-party notices

This repository is licensed under the Apache License 2.0 (`LICENSE`, `NOTICE`). It holds configurations, scripts and
documentation; the code is the `nablapo` library (<https://github.com/sailab-ai/NablaPO>, pinned to 0.1.0), whose own
`THIRD_PARTY_NOTICES.md` lists the third-party code it contains, adapts or re-implements (MuJoCo Warp patches, mjlab
constants, BeyondMimic's tracking reward terms and observations, and others). The setup scripts fetch the third-party
code and data below, which are not part of the repository.

## Code and models

### MuJoCo Menagerie, Unitree G1 (BSD 3-Clause License, Unitree Robotics)

<https://github.com/google-deepmind/mujoco_menagerie>, `unitree_g1/` at commit `f3b6013`; fetched by
`scripts/setup_menagerie.sh`, not shipped. Licence of `unitree_g1/`:

```
Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### nablapo and NablaEngine

Separate packages, licensed under the Apache License 2.0 with their own notices: `nablapo` 0.1.0
(<https://github.com/sailab-ai/NablaPO>) and NablaEngine 1.0.5 (<https://github.com/sailab-ai/NablaEngine>, distribution
`nablaengine`); installed by `scripts/setup_env.sh` from PyPI, not shipped here.

`scripts/setup_nablaengine.sh` (optional) fetches NablaEngine's source at the 1.0.5 release commit `8050a65` and applies
`patches/nablaengine/`, modifications of its source files that follow MuJoCo 3.17's C code
(<https://github.com/google-deepmind/mujoco>, Apache License 2.0, Copyright DeepMind Technologies Limited); the patches
are distributed under the Apache License 2.0.

## Data (never redistributed)

- **LAFAN1** (Ubisoft La Forge), licensed CC BY-NC-ND 4.0, and its Unitree G1 retargets in the Hugging Face dataset
  `lvhaidong/LAFAN1_Retargeting_Dataset`: downloaded by `scripts/download_lafan1.sh`. The repository contains only
  their SHA-256 checksums (`scripts/lafan1_g1.sha256`). The dataset's repository (at the revision the script pins)
  declares the BSD 3-Clause License in its `LICENSE` file ("Copyright (c) 2016-2024 HangZhou YuShu TECHNOLOGY CO.,LTD.
  ("Unitree Robotics")"), and its dataset card states that LAFAN1 is licensed under the Creative Commons
  Attribution-NonCommercial-NoDerivatives 4.0 International Public License; the card's metadata names no licence.

## Methods followed

The configurations use the methods of these published works (the library code cites them in its docstrings): SuperMimic (Liao et al. 2026, arXiv:2610.28480;
environment, actor, reset sampling), PODS (Zamora Mora et al. 2021, "PODS: Policy Optimization via Differentiable
Simulation"; action targets), BeyondMimic (Liao et al. 2025, arXiv:2508.08241; reward, observations), BlinkMimic (Chen
2026, <https://github.com/fuyichen0725/blinkmimic>; Muon on the actor, the early learning-rate boost and the
evaluation-guided resets) and InstantTrack (<https://github.com/Huy-Quang-Dao/instantTrack>; policy averaging and
residual actions).
