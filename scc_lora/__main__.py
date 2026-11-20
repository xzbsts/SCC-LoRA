import argparse
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="SCC-LoRA command line.")
    parser.add_argument("command", choices=("train", "eval"))
    command = parser.parse_args(args[:1]).command
    if command == "train":
        from .train import main as run
    else:
        from .evaluate import main as run
    run(args[1:])


if __name__ == "__main__":
    main()
