# Camera Exposure Control via Reinforcement Learning

Project for the Reinforcement Learning course (Master's, Semester 2). We are
reproducing the paper [**Learning to Control Camera Exposure via Reinforcement
Learning**](https://arxiv.org/abs/2404.01636) (Lee et al., CVPR 2024). The
paper trains an SAC agent in a real-world darkroom; we instead use the public
**Exposure Control Dataset** released with [Shin et al., 2022](https://arxiv.org/abs/1907.12646)
as an offline, dataset-driven simulator.

This repository contains a clean, modular baseline ready to extend toward the
full paper reproduction. The large dataset is meant to stay local and is not
versioned in Git.

---

## 1. Paper at a glance

| Aspect            | Paper (Lee et al. 2024)                                        |
|-------------------|----------------------------------------------------------------|
| Algorithm         | Soft Actor-Critic (SAC), off-policy                            |
| State             | column-mean of grayscale RoI, resized to 128, last 3 frames    |
| Action            | continuous `(Δexposure_time, Δgain)`                           |
| Reward            | brightness target + flicker penalty + noise/sharpness penalty  |
| Training env      | physical darkroom with controllable LEDs                       |
| Network           | 3-layer MLP, 256 units, ReLU                                   |

The reward terms (paper's Eq. 4–7) we implement in [`rewards.py`](src/camera_exposure_rl/rewards.py):

```
R_mean   = mean( |I - 0.5|^p_m )            # distance from mid-tone (penalty)
R_flk    = mean( |I_t - I_{t-1}| )          # flicker (penalty)
R_sharp  = mean( |Sobel(I)| )               # sharpness (bonus)
R_total  = -w_m·R_mean - w_f·R_flk + w_s·R_sharp
```

Note on signs: the paper reports `w_m=1.5, w_f=-1.0, w_n=-0.1` with the raw
penalty/sharpness magnitudes; we re-sign the formula above so that all weights
in the config are positive and `R_total` is what we want to **maximise**.

---

## 2. Dataset

We use the dataset stored locally at `Dataset/DataSet_AE/`, captured by Shin
et al. for their own auto-exposure work. Keep this folder out of Git:

- **25 scenes** (10 indoor, 15 outdoor), each lit with a measured lux value
  encoded in the folder name (e.g. `indoor_class_room1_340Lux`).
- For every scene, three folders:
  - `left/`, `right/`: a stereo sweep over the camera parameter grid:
    - 25 ISO indices (0..24, ≈ gain in dB),
    - 22 exposure times (4 000 .. 67 000 µs in 3 000 µs steps),
    - 25 × 22 = 550 images per side.
  - `AE/`: two reference frames captured by the camera's built-in auto-exposure.
- `GT_DetectionLabel/`: a PASCAL-VOC `.xml` per scene, plus a single reference
  `.jpg`, used by Shin et al. for downstream object-detection evaluation.
- `GT_CameraParameter.txt`: stereo intrinsics/extrinsics (not used yet).

If you are setting up a fresh clone, download or copy the dataset into
`Dataset/DataSet_AE/` locally before running the scripts.

Dataset is large and must be downloaded separately. Download the dataset
from [Google Drive dataset](https://drive.google.com/file/d/1DUeByL_ADzGyRpqc0iXA-DxZwLOd5Q-U/view?usp=sharing)
and place it into `Dataset/DataSet_AE/`.

This grid is exactly what we need to build an *offline* RL simulator: every
state in the environment maps to an `(iso_idx, exposure_idx)` cell, and the
agent moves on the grid by stepping in either dimension.

---

## 3. Project layout

```
.
├── 2404.01636v1.pdf                   # the paper
├── Dataset/DataSet_AE/                # local dataset input; keep out of Git
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml                   # all hyperparameters live here
├── src/camera_exposure_rl/
│   ├── __init__.py
│   ├── dataset.py                     # SceneGrid: parse folders, index (iso, exp) -> path
│   ├── state.py                       # paper's intensity-history state encoder
│   ├── rewards.py                     # mean / flicker / sharpness terms
│   ├── env.py                         # ExposureEnv (Gymnasium-compatible)
│   ├── replay_buffer.py
│   ├── models.py                      # Q-network (3-layer MLP, paper's sizing)
│   ├── agents.py                      # RandomAgent, DQNAgent
│   └── utils.py                       # seeding, config loading, lightweight logger
├── scripts/
│   ├── inspect_dataset.py             # sanity-check the dataset on disk
│   ├── train.py                       # train an agent from a YAML config
│   └── evaluate.py                    # roll out a trained policy + report metrics
└── tests/
    ├── test_dataset.py
    ├── test_env.py
    └── test_rewards.py
```

---

## 4. Quickstart

### Install

Python 3.10+ is required. We use the conda env `analysis_env` shipped with
the development machine; pinning matters because `unbabel-comet` (already in
that env) requires `numpy<2`, which in turn needs `opencv-python<4.11`:

```powershell
conda activate analysis_env
pip install "opencv-python==4.10.0.84" gymnasium
# numpy / torch / pyyaml / tqdm / matplotlib / pytest are already present
```

For a clean clone (no conda), use the standard recipe instead:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Inspect the dataset

```powershell
python scripts/inspect_dataset.py --root Dataset/DataSet_AE
```

Prints per-scene statistics: number of images, ISO/exposure ranges, image
dimensions, missing cells (if any).

### Train a baseline DQN agent

```powershell
python scripts/train.py --config configs/default.yaml
```

Checkpoints land in `runs/<timestamp>/`. Training logs are written as JSONL.

### Evaluate

```powershell
python scripts/evaluate.py --checkpoint runs/<timestamp>/policy.pt --episodes 50
```

Compares the learned policy against (1) a random baseline, (2) the dataset's
built-in AE reference image (treated as the "oracle") in terms of:
- average brightness distance from mid-tone,
- mean episode reward,
- number of steps to convergence.

---

## 5. Walkthrough — see the agent in action

The fastest path from "I just cloned this" to "I can see what the agent does":

### Step 1 — sanity-check the dataset

```powershell
python scripts/inspect_dataset.py --root Dataset/DataSet_AE
```

You should see 25 scenes, all with 550 grid cells. Note that **outdoor scenes
use a different parameter grid** (11 ISO × 50 ExpT, 100–7450 µs) than indoor
scenes (25 ISO × 22 ExpT, 4–67 ms) — the code handles this automatically.

### Step 2 — visualise an *untrained* (random) policy

```powershell
python scripts/visualize_episode.py --random `
    --scene indoor_class_room1_340Lux --start-iso 0 --start-exp 0 --fps 2
```

Outputs go into `viz/indoor_class_room1_340Lux__random/`:
- `frame_0000.png` ... `frame_NNNN.png` — one composite per step, with the
  camera image, the trajectory on the grid, and the brightness-penalty / reward curves,
- `episode.gif` — the animation,
- `trace.txt` — text log line-per-step.

Random policy walks aimlessly and never hits mid-tone — that is the baseline.

### Step 3 — train a quick DQN (~5–10 min on CPU)

```powershell
python scripts/train.py --config configs/quick.yaml
```

Watch the console: `train/return_mean_20` should rise and
`eval/final_brightness_penalty` should fall. The checkpoint and a copy of the
config land in `runs/<timestamp>/`.

For a thorough run (~hours, but better policies), use `configs/default.yaml`.

### Step 4 — visualise the *trained* policy

```powershell
$ckpt = (Get-ChildItem runs | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName + "\policy.pt"
python scripts/visualize_episode.py --checkpoint $ckpt `
    --scene indoor_class_room1_340Lux --start-iso 0 --start-exp 0 --fps 2
```

Compare side-by-side with Step 2: the trained agent should walk decisively
toward mid-tone instead of wandering.

### Step 5 — quantitative evaluation

```powershell
python scripts/evaluate.py --checkpoint $ckpt --episodes 50
```

Prints `random` vs `dqn` on the eval scenes — `return_mean` higher and
`final_brightness_penalty` lower mean the agent learned.

### Step 6 — compare against the dataset's AE oracle

```powershell
python scripts/compare_with_ae.py --checkpoint $ckpt `
    --scene indoor_class_room1_340Lux --start-iso 0 --start-exp 0
```

Saves `viz/<scene>__compare/panel.png` showing **AE reference | random final |
DQN final** side-by-side, with the brightness penalty for each. The AE
reference is the image that the camera's built-in auto-exposure produced for
this lighting — that is the oracle target.

---

## 6. What lives in each file

| File                                   | Purpose                                                                              |
|----------------------------------------|--------------------------------------------------------------------------------------|
| `src/.../dataset.py`                   | `SceneGrid` parses one scene's folder and exposes `(iso_idx, exp_idx) -> image`.      |
| `src/.../state.py`                     | Implements the paper's column-mean → resize-128 → stack-3-frames state encoder.      |
| `src/.../rewards.py`                   | Brightness, flicker, sharpness terms. Returns components for logging.                 |
| `src/.../env.py`                       | Gymnasium env wiring everything together; 5 discrete actions on the grid.            |
| `src/.../replay_buffer.py`             | Numpy-backed FIFO buffer for off-policy learning.                                    |
| `src/.../models.py`                    | The `MLP` (3×256 ReLU, paper's sizing) used as the Q-network.                        |
| `src/.../agents.py`                    | `RandomAgent` baseline + `DQNAgent` (target net, ε-greedy, smooth-L1 loss).          |
| `src/.../utils.py`                     | YAML config loading, seeding everything (random/numpy/torch), JSONL logger, run dirs. |
| `scripts/inspect_dataset.py`           | One-shot sanity report on the on-disk dataset.                                       |
| `scripts/train.py`                     | Reads YAML config, builds env list, runs the DQN training loop.                      |
| `scripts/evaluate.py`                  | Greedy roll-out of a checkpoint vs random, prints a metrics table.                   |
| `scripts/visualize_episode.py`         | Per-step composite frames + GIF + text log for one episode.                          |
| `scripts/compare_with_ae.py`           | Side-by-side panel: AE reference / random final / DQN final.                         |
| `configs/default.yaml`                 | Production-style config (50k steps, 3×256 MLP).                                      |
| `configs/quick.yaml`                   | ~5–10 min training run that already beats random clearly.                            |
| `configs/smoke.yaml`                   | 600-step config used purely to sanity-check the code path.                           |
| `tests/`                               | Unit tests (rewards, state) + integration tests (dataset, env).                      |

---

## 7. Notes on our adaptation

- The paper uses **continuous** Δexp / Δgain. Our dataset is a **discrete grid**,
  so DQN with `{ISO+, ISO-, ExpT+, ExpT-, no-op}` is the natural baseline.
  Switching to SAC requires a generative simulator (e.g. interpolating images
  between grid cells) — left as future work.
- The paper trains across dynamic lighting via curriculum on a physical setup.
  Our environment instead **resets to a random scene + random starting cell**
  each episode, then keeps the lighting fixed within an episode. This matches
  the "static" stage of the paper's curriculum.
- All hyperparameters are exposed in [`configs/default.yaml`](configs/default.yaml);
  no magic numbers in code.
