"""Independent inference: ``python test.py --input samples/subject105_sample.dat.gz``.

Reads raw PAMAP2 rows, applies the preprocessing stored with the model and
prints one prediction per window. Neither the full dataset nor training is needed.
"""

import argparse

import joblib

from src.inference import predict_file
from src.utils import load_config


def main() -> None:
    """Predict the activity of every window of a raw file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="raw PAMAP2 file, .dat or .dat.gz")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", help="saved model; defaults to the path in the configuration")
    arguments = parser.parse_args()

    model_path = arguments.model or load_config(arguments.config)["paths"]["model_file"]
    table = predict_file(joblib.load(model_path), arguments.input)
    print(table.to_string(index=False, formatters={"score": "{:.2f}".format}))
    labelled = table[table["true_activity"] != "unknown"]
    if len(labelled):
        n_correct = (labelled["predicted_activity"] == labelled["true_activity"]).sum()
        print(f"\nCorrect windows: {n_correct}/{len(labelled)}")


if __name__ == "__main__":
    main()
