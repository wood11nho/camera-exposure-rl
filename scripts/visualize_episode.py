"""Render one episode as a sequence of frames + an animated GIF.

Use this to *see* what the agent does, step by step:

    # untrained random policy
    python scripts/visualize_episode.py --random --scene indoor_class_room1_340Lux

    # trained DQN policy
    python scripts/visualize_episode.py --checkpoint runs/<ts>/policy.pt \
        --scene indoor_class_room1_340Lux

Outputs land in `viz/<scene>__<tag>/`:
- `frame_0001.png`, ... — composite figure for every step,
- `episode.gif` — the same frames stitched together,
- `trace.txt` — a human-readable line per step.

Each frame shows:
- the camera image the agent currently observes (with the RoI box drawn on it),
- the trajectory walked so far on the (ISO_idx, ExpT_idx) grid,
- the brightness penalty over time,
- the cumulative reward over time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import PillowWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camera_exposure_rl.agents import DQNAgent, RandomAgent
from camera_exposure_rl.dataset import SceneGrid
from camera_exposure_rl.env import (
    ACTION_EXP_DOWN,
    ACTION_EXP_UP,
    ACTION_ISO_DOWN,
    ACTION_ISO_UP,
    ACTION_NOOP,
    EnvConfig,
    ExposureEnv,
    N_ACTIONS,
)
from camera_exposure_rl.rewards import RewardConfig
from camera_exposure_rl.state import StateConfig
from camera_exposure_rl.utils import load_config, resolve_device, seed_everything

ACTION_NAMES = {
    ACTION_NOOP: "NOOP",
    ACTION_ISO_DOWN: "ISO-",
    ACTION_ISO_UP: "ISO+",
    ACTION_EXP_DOWN: "ExpT-",
    ACTION_EXP_UP: "ExpT+",
}


def _build_env_from_config(cfg: dict, scene_dir: Path) -> ExposureEnv:
    state_cfg = StateConfig(
        roi_height=cfg["state"]["roi"]["height"],
        roi_width=cfg["state"]["roi"]["width"],
        resize_width=cfg["state"]["resize_width"],
        history=cfg["state"]["history"],
    )
    reward_cfg = RewardConfig(
        brightness_target=cfg["reward"]["brightness_target"],
        brightness_p=cfg["reward"]["brightness_p"],
        w_mean=cfg["reward"]["weights"]["mean"],
        w_flicker=cfg["reward"]["weights"]["flicker"],
        w_sharpness=cfg["reward"]["weights"]["sharpness"],
    )
    env_cfg = EnvConfig(
        max_episode_steps=cfg["env"]["max_episode_steps"],
        early_termination=cfg["env"]["early_termination"],
        convergence_threshold=cfg["env"]["convergence_threshold"],
        convergence_patience=cfg["env"]["convergence_patience"],
    )
    scene = SceneGrid(scene_dir, side=cfg["dataset"]["side"])
    return ExposureEnv(scene, state_cfg, reward_cfg, env_cfg)


def _render_frame(
    frame_bgr: np.ndarray,
    history: dict[str, list],
    env: ExposureEnv,
    step_idx: int,
    action_id: int | None,
    out_path: Path,
) -> None:
    """Save one composite figure summarising the current step."""
    fig = plt.figure(figsize=(12, 6.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.4, 1.0])
    ax_img = fig.add_subplot(gs[0, 0])
    ax_traj = fig.add_subplot(gs[0, 1])
    ax_bright = fig.add_subplot(gs[1, 0])
    ax_reward = fig.add_subplot(gs[1, 1])

    # --- camera frame with RoI box -----------------------------------------
    h, w = frame_bgr.shape[:2]
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rh = min(env.state_config.roi_height, h)
    rw = min(env.state_config.roi_width, w)
    y0, x0 = (h - rh) // 2, (w - rw) // 2
    ax_img.imshow(img_rgb)
    ax_img.add_patch(
        plt.Rectangle((x0, y0), rw, rh, edgecolor="lime", linewidth=2, fill=False)
    )
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    action_label = ACTION_NAMES.get(action_id, "—") if action_id is not None else "reset"
    iso_idx = history["iso"][-1]
    exp_idx = history["exp"][-1]
    iso_db = env.scene.spec.iso_indices[iso_idx]
    exp_us = env.scene.spec.exposure_us[exp_idx]
    ax_img.set_title(
        f"step {step_idx:>2}  action={action_label:<5}  "
        f"ISO_idx={iso_idx:>2} ({iso_db} dB)  ExpT={exp_us:>5} us"
    )

    # --- trajectory on the (iso, exp) grid ---------------------------------
    n_iso, n_exp = env.scene.spec.n_iso, env.scene.spec.n_exp
    ax_traj.set_xlim(-0.5, n_exp - 0.5)
    ax_traj.set_ylim(-0.5, n_iso - 0.5)
    ax_traj.invert_yaxis()
    ax_traj.set_xlabel("exposure index ->")
    ax_traj.set_ylabel("ISO index ->")
    ax_traj.set_title("trajectory on the (ISO, ExpT) grid")
    ax_traj.grid(True, alpha=0.2)
    ax_traj.plot(history["exp"], history["iso"], "-o", color="steelblue", markersize=4)
    ax_traj.scatter(
        [history["exp"][-1]], [history["iso"][-1]], color="crimson", s=80, zorder=5,
        label="now",
    )
    ax_traj.legend(loc="upper right")

    # --- brightness penalty over time --------------------------------------
    ax_bright.plot(history["r_mean"], color="orange")
    ax_bright.axhline(env.env_config.convergence_threshold, color="green", linestyle="--",
                      linewidth=1, label="convergence threshold")
    ax_bright.set_title("brightness penalty (lower = better)")
    ax_bright.set_xlabel("step")
    ax_bright.set_ylim(bottom=0)
    ax_bright.legend(loc="upper right", fontsize=8)
    ax_bright.grid(True, alpha=0.2)

    # --- cumulative reward over time ---------------------------------------
    cumret = np.cumsum(history["reward"])
    ax_reward.plot(cumret, color="purple")
    ax_reward.set_title("cumulative reward")
    ax_reward.set_xlabel("step")
    ax_reward.grid(True, alpha=0.2)

    fig.suptitle(
        f"{env.scene.name}   |   lux={env.scene.lux}", fontsize=12, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def _stitch_gif(frame_paths: list[Path], gif_path: Path, fps: float) -> None:
    """Combine the saved PNG frames into an animated GIF using Pillow."""
    if not frame_paths:
        return
    from PIL import Image

    images = [Image.open(p) for p in frame_paths]
    duration_ms = int(1000 / fps)
    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        loop=0,
        duration=duration_ms,
        optimize=True,
    )


def run(args: argparse.Namespace) -> Path:
    config_path = args.config or (
        args.checkpoint.parent / "config.yaml" if args.checkpoint else
        ROOT / "configs" / "default.yaml"
    )
    cfg = load_config(config_path)
    rng = seed_everything(args.seed if args.seed is not None else cfg["seed"])
    device = resolve_device(cfg["device"])

    scene_dir = Path(cfg["dataset"]["root"]) / args.scene
    if not scene_dir.exists():
        raise FileNotFoundError(f"Scene folder not found: {scene_dir}")
    env = _build_env_from_config(cfg, scene_dir)

    if args.random:
        agent = RandomAgent(N_ACTIONS, rng)
        tag = "random"
    else:
        if args.checkpoint is None:
            raise ValueError("Pass either --random or --checkpoint <path>")
        agent = DQNAgent.load(args.checkpoint, device, rng)
        agent.q_net.eval()
        tag = "dqn"

    out_dir = ROOT / "viz" / f"{args.scene}__{tag}"
    if out_dir.exists():
        for f in out_dir.iterdir():
            f.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    history: dict[str, list] = {"iso": [], "exp": [], "r_mean": [], "reward": []}
    trace_lines: list[str] = []
    frame_paths: list[Path] = []

    obs, info = env.reset(
        seed=args.seed,
        options={"iso_idx": args.start_iso, "exp_idx": args.start_exp}
        if args.start_iso is not None and args.start_exp is not None else None,
    )
    history["iso"].append(info["iso_idx"])
    history["exp"].append(info["exp_idx"])
    # Compute initial brightness/reward without taking a step — re-use env internals.
    initial_frame = env.scene.load(info["iso_idx"], info["exp_idx"])
    from camera_exposure_rl.rewards import combined_reward
    roi0 = env.encoder.last_roi(initial_frame)
    r0, comp0 = combined_reward(roi0, None, env.reward_config)
    history["r_mean"].append(comp0["r_mean"])
    history["reward"].append(r0)
    frame_path = out_dir / "frame_0000.png"
    _render_frame(initial_frame, history, env, step_idx=0, action_id=None, out_path=frame_path)
    frame_paths.append(frame_path)
    trace_lines.append(
        f"step 00  reset            iso_idx={info['iso_idx']:>2}  "
        f"exp_idx={info['exp_idx']:>2}  r_mean={comp0['r_mean']:.4f}  "
        f"reward={r0:+.4f}"
    )

    with torch.no_grad():
        for step in range(1, env.env_config.max_episode_steps + 1):
            action = agent.act(obs, greedy=True)
            obs, reward, terminated, truncated, info = env.step(action)
            history["iso"].append(info["iso_idx"])
            history["exp"].append(info["exp_idx"])
            history["r_mean"].append(info["r_mean"])
            history["reward"].append(reward)

            current_frame = env.scene.load(info["iso_idx"], info["exp_idx"])
            frame_path = out_dir / f"frame_{step:04d}.png"
            _render_frame(current_frame, history, env, step, action, frame_path)
            frame_paths.append(frame_path)

            trace_lines.append(
                f"step {step:>2}  action={ACTION_NAMES[action]:<5}  "
                f"iso_idx={info['iso_idx']:>2}  exp_idx={info['exp_idx']:>2}  "
                f"r_mean={info['r_mean']:.4f}  reward={reward:+.4f}"
                + ("  [terminated]" if terminated else "")
                + ("  [truncated]" if truncated else "")
            )
            print(trace_lines[-1])
            if terminated or truncated:
                break

    (out_dir / "trace.txt").write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    gif_path = out_dir / "episode.gif"
    _stitch_gif(frame_paths, gif_path, fps=args.fps)
    print(f"\n[viz] {len(frame_paths)} frames -> {out_dir}")
    print(f"[viz] gif -> {gif_path}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, help="Scene folder name under Dataset/DataSet_AE")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path, help="Path to a trained policy.pt")
    group.add_argument("--random", action="store_true", help="Use a random policy instead")
    parser.add_argument("--config", type=Path, default=None,
                        help="YAML config (default: the one next to the checkpoint, "
                             "or configs/default.yaml for --random)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=float, default=2.0, help="Frames-per-second of the output GIF")
    parser.add_argument("--start-iso", type=int, default=None)
    parser.add_argument("--start-exp", type=int, default=None)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
