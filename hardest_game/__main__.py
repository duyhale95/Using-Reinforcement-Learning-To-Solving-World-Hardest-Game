"""Command-line entry point for play, training, and experiment artifacts."""

import argparse
import json

from .paths import LOCAL_RUNS, PROJECT_ROOT, project_path

LEVELS = ("Level1", "Level2", "Level3")
ALGORITHMS = ("DQN", "Double_DQN")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def model_paths():
    yield from sorted((LOCAL_RUNS / "checkpoints").glob("*.pth"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and play the World's Hardest Game.")
    commands = parser.add_subparsers(dest="command", required=True)

    human = commands.add_parser("human", help="play a level with the arrow keys")
    human.add_argument("level", choices=LEVELS)

    training = commands.add_parser("train", help="train or resume a policy")
    training.add_argument("level", choices=LEVELS)
    training.add_argument("algorithm", choices=ALGORITHMS)
    training.add_argument("--episodes", type=positive, default=3000)
    training.add_argument("--eval-interval", type=positive, default=300)
    training.add_argument("--eval-games", type=positive, default=50, help="evaluation games (minimum 20)")
    training.add_argument("--output", type=project_path, default=LOCAL_RUNS, help="experiment directory")
    training.add_argument("--render", action="store_true", help="draw training steps")

    play = commands.add_parser("play", help="evaluate a saved policy")
    play.add_argument("level", choices=LEVELS)
    play.add_argument("algorithm", choices=ALGORITHMS)
    play.add_argument("--games", type=positive, default=5)
    model = play.add_mutually_exclusive_group()
    model.add_argument("--best", action="store_true", help="choose the BEST snapshot")
    model.add_argument("--checkpoint", type=project_path, help="load a specific .pth file")
    play.add_argument("--render", action="store_true", help="draw the first game")
    play.add_argument("--record", type=project_path, help="render and record the first game to an MP4")

    commands.add_parser("models", help="list locally trained checkpoints")

    plot = commands.add_parser("plot", help="plot a training results JSON")
    plot.add_argument("results", type=project_path)
    plot.add_argument("output", type=project_path)

    args = parser.parse_args(argv)
    try:
        if args.command == "models":
            paths = list(model_paths())
            if not paths:
                print("No locally trained .pth checkpoints found in artifacts/local/checkpoints. Run 'python -m hardest_game train ...' first.")
            for path in paths:
                print(path.relative_to(PROJECT_ROOT))
        elif args.command == "human":
            from .ui.human import play_human

            if play_human(args.level):
                print(f"{args.level} complete.")
        elif args.command == "train":
            from .rl.training import train

            train(args.level, args.algorithm, args.episodes, args.eval_interval, args.eval_games,
                  args.output, render=args.render)
        elif args.command == "play":
            name = f"{args.algorithm}_{args.level}{'_BEST' if args.best else ''}.pth"
            if args.checkpoint is None:
                paths = [path for path in model_paths() if path.name == name]
                if not paths:
                    parser.error(f"checkpoint {name} is missing. Train a policy or pass --checkpoint.")
                args.checkpoint = paths[-1]
            if not args.checkpoint.is_file():
                parser.error(f"checkpoint does not exist: {args.checkpoint}")
            if args.record is not None and args.record.suffix.lower() != ".mp4":
                parser.error("--record requires an .mp4 output path")

            from .rl.agent import AdvancedAgent
            from .rl.evaluation import evaluate

            agent = AdvancedAgent(args.algorithm)
            agent.load_model(args.checkpoint)
            print(f"Loaded {args.checkpoint} (episode {agent.n_games})")
            print(json.dumps(evaluate(agent, args.level, args.games, render=args.render, record=args.record), indent=2))
        elif args.command == "plot":
            from .rl.reporting import plot_results

            results = json.loads(args.results.read_text(encoding="utf-8"))
            plot_results(results, args.output)
            print(f"Plot saved to {args.output}")
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
