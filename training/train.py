import argparse
from time import perf_counter

from agents.paths import CHECKPOINTS, DEFAULT_CHECKPOINT, checkpoint_path


def main():
    parser = argparse.ArgumentParser(description='Offline Roadies PPO. Training is opt-in and starts with fresh weights by default.')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cycles", "--rollouts", dest="rollouts", type=int,
                      help="number of PPO cycles, each with 2,048 decisions and one update")
    mode.add_argument("--benchmark", action="store_true", help="time one rollout without learning or saving")
    parser.add_argument("--fast", action="store_true", help="run four independent roads in parallel")
    parser.add_argument("--checkpoint", type=checkpoint_path, help="start from saved weights and cycle count with a fresh optimizer")
    parser.add_argument("--output", type=checkpoint_path, default=DEFAULT_CHECKPOINT, help="new weights file saved after each cycle (default: checkpoints/ppo.pt)")
    parser.add_argument("--save-at", type=int, nargs="+", default=[], metavar="CYCLE",
                        help="also save numbered weights at these absolute cycle counts, e.g. 100 250 500")
    args = parser.parse_args()
    if args.benchmark and args.save_at:
        parser.error("--save-at requires --cycles")
    if args.rollouts is not None and args.rollouts < 1:
        parser.error("--cycles must be positive")
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if not args.benchmark:
        if args.output.parent.resolve() == CHECKPOINTS:
            CHECKPOINTS.mkdir(exist_ok=True)
        if args.output.exists():
            parser.error("output already exists, choose a new filename with --output")
        if not args.output.parent.is_dir():
            parser.error("output directory does not exist")

    import torch
    from agents.agent import DEVICE, roadies_trainer

    torch.set_num_threads(1)
    count = 4 if args.fast else 1
    print(f"Roadies PPO | {count} simulation(s) | {DEVICE}", flush=True)
    if args.benchmark:
        with roadies_trainer(fast=args.fast, checkpoint=args.checkpoint) as trainer:
            started = perf_counter()
            trainer.collect_rollout()
            elapsed = perf_counter() - started
            size = len(trainer.buffer)
            print(f"{size} decisions in {elapsed:.2f}s | {size / elapsed:.0f} decisions/s")
            print("Benchmark only. No learning or saving.")
        return

    with roadies_trainer(fast=args.fast, checkpoint=args.checkpoint) as trainer:
        start = trainer.model.training_cycles.item()
        end = start + args.rollouts
        snapshots = {}
        for cycle in sorted(set(args.save_at)):
            if not start < cycle <= end:
                parser.error(f"--save-at must be within cycles {start + 1} through {end}")
            path = args.output.with_name(f"{args.output.stem}_{cycle}{args.output.suffix}")
            if path.exists():
                parser.error(f"checkpoint already exists: {path}. Choose another --output name")
            snapshots[cycle] = path
        trainer.train(args.rollouts, args.output, snapshots=snapshots)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
