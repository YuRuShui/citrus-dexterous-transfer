"""Command-line entry points for the six-method Burgers-v2 study."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import torch
from stable_baselines3.common.monitor import Monitor

from method_registry import build_model, make_method_env
from paper_evaluate import evaluate, read_fruit, summarize
from paper_paths import FORMAL_SEEDS
from training_curriculum import TrainingCurriculum, STAGE_TIMESTEPS

METHODS = ("FFC", "D-PPO", "R-PPO", "MR-PPO", "L-R-PPO", "L-MR-PPO")


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    base = make_method_env(
        args.method, mesh_dir=args.mesh_dir, observer_model_dir=args.observer_dir,
        observer_device=args.device,
    )
    env = Monitor(TrainingCurriculum(base, training_seed=args.seed),
                  filename=str(args.output / "monitor.csv"))
    with closing(env):
        model = build_model(env, args.method, args.seed, device=args.device)
        (args.output / "run_config.json").write_text(json.dumps({
            "method_id": args.method, "seed": args.seed,
            "device": str(model.device), "smoke_test": args.smoke,
            "rollout_length": model.n_steps, "stage_timesteps": STAGE_TIMESTEPS,
        }, indent=2) + "\n")
        if args.smoke:
            model.learn(total_timesteps=model.n_steps)
            model.save(args.output / "smoke_model.zip")
            return
        for stage in range(1, 5):
            model.learn(total_timesteps=STAGE_TIMESTEPS, reset_num_timesteps=stage == 1)
            if model.num_timesteps != stage * STAGE_TIMESTEPS:
                raise RuntimeError("Unexpected curriculum step count")
            model.save(args.output / f"checkpoint_stage{stage}_{model.num_timesteps}_steps.zip")
        model.save(args.output / "final_model.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--method", choices=list(METHODS)[1:], required=True)
    training.add_argument("--seed", type=int, choices=FORMAL_SEEDS, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--smoke", action="store_true", help="Run one unchanged PPO rollout and update")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--method", choices=METHODS, required=True)
    evaluation.add_argument("--fruit", type=Path, required=True)
    evaluation.add_argument("--policy", type=Path)
    evaluation.add_argument("--profiles", nargs="+", choices=[f"P{i}" for i in range(1, 9)],
                            default=[f"P{i}" for i in range(1, 9)])
    evaluation.add_argument("--output", type=Path, required=True)
    for command in (training, evaluation):
        command.add_argument("--mesh-dir", type=Path)
        command.add_argument("--observer-dir", type=Path)
        command.add_argument("--device", default="auto")
        command.add_argument("--torch-threads", type=int)
    args = parser.parse_args()
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    if args.command == "train":
        train(args)
        return
    if len(set(args.profiles)) != len(args.profiles):
        parser.error("Profiles must be unique")
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate(args.method, read_fruit(args.fruit), args.profiles,
                      args.policy, args.mesh_dir, args.device, args.observer_dir)
    with args.output.open("x") as handle:
        json.dump({"summary": summarize(result), "episodes": result}, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
