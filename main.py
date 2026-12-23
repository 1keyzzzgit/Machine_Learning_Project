"""Training entry point: ``python main.py --config configs/config.yaml``."""

import argparse

from src.train import train_final_model
from src.utils import load_config


def main() -> None:
    """Train the retained configuration and save it with its preprocessing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    artifact = train_final_model(config)
    print(f"Trained {artifact['model_name']} at {artifact['settings'].rate_hz} Hz")
    print(f"Hyperparameters: {artifact['params']}")
    print(f"Saved to {config['paths']['model_file']}")


if __name__ == "__main__":
    main()
