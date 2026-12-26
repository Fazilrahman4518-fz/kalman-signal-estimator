from __future__ import annotations
import argparse
import csv
import json
from .model import KalmanFilter1D


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate a noisy scalar signal with a Kalman filter")
    parser.add_argument("--data", default="examples/signal.csv")
    parser.add_argument("--process-variance", type=float, default=0.02)
    parser.add_argument("--measurement-variance", type=float, default=1.0)
    args = parser.parse_args()
    with open(args.data, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    measurements = [float(row["measurement"]) for row in rows]
    truth = [float(row["truth"]) for row in rows]
    model = KalmanFilter1D(args.process_variance, args.measurement_variance, initial_estimate=measurements[0])
    estimates = model.filter(measurements)
    print(json.dumps({"measurements": len(measurements), "final_estimate": estimates[-1].estimate, "final_variance": estimates[-1].variance, "mean_absolute_error": model.mean_absolute_error(estimates, truth)}, indent=2))


if __name__ == "__main__":
    main()
