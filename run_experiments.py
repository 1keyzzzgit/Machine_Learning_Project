"""Run the comparative studies: ``python run_experiments.py [--only e2 e5]``."""

import argparse
import time

from src.experiments import EXPERIMENTS, Study
from src.utils import load_config


def main() -> None:
    """Run the requested studies in their natural order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    arguments = parser.parse_args()

    study = Study(load_config(arguments.config))
    for name, run in EXPERIMENTS.items():
        if name in arguments.only:
            start = time.perf_counter()
            run(study)
            print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
