"""Prediction harness.

Command line:
    python3 harness.py --input_csv <input.csv> --output_csv <predictions.csv>
Writes a CSV with a single column of PD estimates, one per input row, in input order, NO header.

Python:
    from harness import harness;  pds = harness("input.csv")   # or a DataFrame -> list[float]

All fitted parameters are loaded from model.pkl next to this file; nothing is re-estimated.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict  # noqa: E402


def harness(data) -> list:
    if isinstance(data, (str, Path)):
        # read everything as text so no value is silently reinterpreted; cleaning handles the rest
        data = pd.read_csv(data, dtype=str, keep_default_na=False)
    return predict.predict_pd(data, predict.load_model())


def main():
    parser = argparse.ArgumentParser(description="Team Fuchsia probability-of-default harness")
    parser.add_argument("--input_csv", required=True, help="path to the input CSV")
    parser.add_argument("--output_csv", required=True, help="path to write predictions (no header)")
    args = parser.parse_args()
    pds = harness(args.input_csv)
    pd.Series(pds).to_csv(args.output_csv, index=False, header=False)
    print(f"wrote {len(pds)} predictions to {args.output_csv}")


if __name__ == "__main__":
    main()
