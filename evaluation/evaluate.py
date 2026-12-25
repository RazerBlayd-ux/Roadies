import argparse
from pathlib import Path
from statistics import mean

from agents.paths import DEFAULT_CHECKPOINT, REPORTS, checkpoint_path
from agents.performance import PerformanceReport


def evaluate(checkpoint, episodes=40, seed=1001, output=None):
    import torch
    from main import DrivingEpisode, TrafficSimulation, load_driver

    model = load_driver(checkpoint)
    cycle = model.training_cycles.item()
    if output is None:
        output = REPORTS / f"{checkpoint.stem}_cycle_{cycle}.html"
    report = PerformanceReport(output, "Evaluation")
    results = []
    with torch.inference_mode():
        for traffic_seed in range(seed, seed + episodes):
            action_seed = 73000 + traffic_seed
            torch.manual_seed(action_seed)
            episode = DrivingEpisode(TrafficSimulation(traffic_seed))
            observation = episode.observation()
            while not episode.end_reason:
                action, _ = model.drive(observation)
                observation, _, _, _ = episode.step(action)
            results.append({"action_seed": action_seed, **episode.metrics()})

    report.record(cycle, results)
    print(f"Cycle {cycle} | {episodes} episodes | seeds {seed}-{seed + episodes - 1}")
    for key in ("max_distance_m", "max_reward", "end_reward", "max_step_reward",
                "mean_speed_kmh", "max_speed_kmh", "duration_s"):
        values = [row[key] for row in results]
        print(f"{key:>18}   mean {mean(values):8.3f}   best {max(values):8.3f}")
    print(f"Collisions {sum(row['outcome'] == 'Collision' for row in results)}/{episodes}")
    print(report.html_path.resolve(), report.csv_path.resolve(), sep="\n")


def main():
    parser = argparse.ArgumentParser(description='Evaluate a saved Roadies policy on fixed traffic and sampling seeds.')
    parser.add_argument("--checkpoint", type=checkpoint_path, default=DEFAULT_CHECKPOINT, help="weights file (default: checkpoints/ppo.pt)")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1001, help="first traffic seed")
    parser.add_argument("--output", type=Path, help="HTML report path with a companion CSV")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if args.output and args.output.suffix.lower() != ".html":
        parser.error("--output must name an HTML file")
    import torch

    torch.set_num_threads(1)
    evaluate(args.checkpoint, args.episodes, args.seed, args.output)


if __name__ == "__main__":
    main()
