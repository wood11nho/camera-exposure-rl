"""Evaluate a trained policy and compare it against a random baseline.

Usage:
    python scripts/evaluate.py --checkpoint runs/<ts>/policy.pt --episodes 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camera_exposure_rl.agents import DQNAgent, RandomAgent
from camera_exposure_rl.dataset import SceneGrid, discover_scenes, split_scenes
from camera_exposure_rl.env import ExposureEnv, EnvConfig, N_ACTIONS
from camera_exposure_rl.rewards import RewardConfig
from camera_exposure_rl.state import StateConfig
from camera_exposure_rl.utils import load_config, resolve_device, seed_everything


def _build_envs(cfg: dict, paths: list[Path]) -> list[ExposureEnv]:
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
    side = cfg["dataset"]["side"]
    return [
        ExposureEnv(SceneGrid(p, side=side), state_cfg, reward_cfg, env_cfg)
        for p in paths
    ]


def rollout(agent, envs: list[ExposureEnv], episodes: int) -> dict[str, float]:
    returns: list[float] = []
    final_brightness: list[float] = []
    convergence_steps: list[int] = []
    for ep in range(episodes):
        env = envs[ep % len(envs)]
        obs, _ = env.reset(seed=ep)
        ep_return = 0.0
        last_info: dict = {}
        for _ in range(env.env_config.max_episode_steps):
            action = agent.act(obs, greedy=True)
            obs, reward, terminated, truncated, last_info = env.step(action)
            ep_return += reward
            if terminated or truncated:
                break
        returns.append(ep_return)
        final_brightness.append(last_info["r_mean"])
        convergence_steps.append(last_info["step"])
    return {
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "final_brightness_penalty": float(np.mean(final_brightness)),
        "steps_to_done": float(np.mean(convergence_steps)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained policy.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Defaults to the config dumped next to the checkpoint.",
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--split", choices=("eval", "train", "all"), default="eval")
    args = parser.parse_args()

    config_path = args.config or args.checkpoint.parent / "config.yaml"
    cfg = load_config(config_path)
    rng = seed_everything(cfg["seed"])
    device = resolve_device(cfg["device"])

    scenes = discover_scenes(Path(cfg["dataset"]["root"]))
    train_paths, eval_paths = split_scenes(scenes, cfg["dataset"].get("eval_scenes"))
    paths = {
        "eval": eval_paths or train_paths[-1:],
        "train": train_paths,
        "all": scenes,
    }[args.split]
    envs = _build_envs(cfg, paths)
    print(f"[eval] split={args.split} ({len(envs)} scenes), episodes={args.episodes}")

    random_agent = RandomAgent(N_ACTIONS, rng)
    dqn_agent = DQNAgent.load(args.checkpoint, device, rng)

    print("[eval] rolling out random policy")
    random_metrics = rollout(random_agent, envs, args.episodes)
    print("[eval] rolling out trained DQN policy")
    with torch.no_grad():
        dqn_agent.q_net.eval()
        dqn_metrics = rollout(dqn_agent, envs, args.episodes)

    print()
    print(f"{'metric':<32}{'random':>14}{'dqn':>14}")
    for k in random_metrics:
        print(f"{k:<32}{random_metrics[k]:>14.4f}{dqn_metrics[k]:>14.4f}")


if __name__ == "__main__":
    main()
