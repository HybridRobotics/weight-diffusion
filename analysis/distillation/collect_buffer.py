r"""Collect a behaviour-cloning buffer by rolling out an RL teacher in mjlab
(paper Table IX). Needs an mjlab installation; run it with mjlab's Python.

Each control step stores (actor observation, deterministic teacher action).
Rollouts keep the teacher's training conditions: observation corruption,
random pushes, domain randomization and reference-state initialization stay
on, so the buffer covers perturbed states the teacher recovers from. Tracking
episodes start at frame 0 of the reference motion; the environments are reset
(and randomization resampled) between replays.

    python analysis/distillation/collect_buffer.py --motion walking \
        --teacher data/analysis/walking/rl/seed_0.pt --out buffers/walking/seed_0.pt
    python analysis/distillation/collect_buffer.py --motion dancing --motion-file dancing.npz \
        --teacher data/analysis/dancing/rl/seed_0.pt --out buffers/dancing/seed_0.pt

Rollout sizes (N_env x T x replays):
    walking   1024 x 500 x 2 = 1,024,000 samples
    dancing    512 x 892 x 2 =   913,408 samples  (episodes lengthened to 20 s so
                                                    the 892-frame clip fits)
    spinkick   512 x 232 x 8 =   950,272 samples
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends

PRESETS = {
    "walking":  dict(task_id="Mjlab-Velocity-Flat-Unitree-G1",
                     num_envs=1024, num_steps=500, num_replays=2, episode_length_s=None),
    "dancing":  dict(task_id="Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation",
                     num_envs=512, num_steps=892, num_replays=2, episode_length_s=20.0),
    "spinkick": dict(task_id="Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation",
                     num_envs=512, num_steps=232, num_replays=8, episode_length_s=None),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motion", choices=list(PRESETS), required=True)
    p.add_argument("--teacher", required=True, help="RL teacher checkpoint.")
    p.add_argument("--out", required=True, help="Output buffer .pt.")
    p.add_argument("--motion-file", default=None,
                   help="Reference motion .npz (dancing, spinkick); analysis/README.md says how to build it.")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cfg = PRESETS[args.motion]

    configure_torch_backends()
    torch.manual_seed(args.seed)

    env_cfg = load_env_cfg(cfg["task_id"], play=False)
    agent_cfg = load_rl_cfg(cfg["task_id"])
    env_cfg.scene.num_envs = cfg["num_envs"]
    if cfg["episode_length_s"] is not None:
        env_cfg.episode_length_s = cfg["episode_length_s"]

    motion_cmd = env_cfg.commands.get("motion")
    if isinstance(motion_cmd, MotionCommandCfg):
        if args.motion_file is None or not Path(args.motion_file).is_file():
            raise SystemExit(f"{args.motion} is a tracking task: pass --motion-file <motion.npz> "
                             f"(see analysis/README.md)")
        motion_file = Path(args.motion_file)
        motion_cmd.motion_file = str(motion_file.resolve())
        motion_cmd.sampling_mode = "start"

    # The analysis teachers were trained with observation normalization.
    sd = torch.load(args.teacher, map_location="cpu", weights_only=True)["actor_state_dict"]
    agent_cfg.actor.obs_normalization = any(k.startswith("obs_normalizer.") for k in sd)

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=args.device),
                             clip_actions=agent_cfg.clip_actions)
    runner = (load_runner_cls(cfg["task_id"]) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device=args.device)
    runner.load(str(Path(args.teacher).resolve()), load_cfg={"actor": True}, strict=True,
                map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    obs = env.get_observations()
    with torch.no_grad():
        out_dim = policy(obs).shape[-1]
    n_env, total = cfg["num_envs"], cfg["num_envs"] * cfg["num_steps"] * cfg["num_replays"]
    obs_buf = torch.empty(total, obs["actor"].shape[-1], dtype=torch.float32)
    act_buf = torch.empty(total, out_dim, dtype=torch.float32)

    i = 0
    for replay in range(cfg["num_replays"]):
        if replay > 0:
            env.reset()
            obs = env.get_observations()
        for _ in range(cfg["num_steps"]):
            with torch.no_grad():
                action = policy(obs)
            obs_buf[i:i + n_env] = obs["actor"].cpu()
            act_buf[i:i + n_env] = action.cpu()
            i += n_env
            obs, _, _, _ = env.step(action)
        print(f"[buffer] replay {replay + 1}/{cfg['num_replays']} done ({i:,} samples)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"obs": obs_buf, "action": act_buf,
                "meta": {"motion": args.motion, "teacher": Path(args.teacher).name, **cfg}}, out)
    print(f"[buffer] saved {total:,} samples -> {out}")


if __name__ == "__main__":
    main()
