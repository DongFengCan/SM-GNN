"""Summarize every planned seed of one experiment from its saved run directories."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev


def score(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Expected a metric in [0, 1], received {value}")
    return value


def evaluate(directory, seed, ablation):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if int(config["seed"]) != seed:
        raise ValueError(f"Unexpected seed in {directory}")
    metrics = json.loads((directory / "test_metrics.json").read_text(encoding="utf-8"))
    result = {"Test OA": score(metrics["overall_accuracy"]), "Test macro F1": score(metrics["f1_score"])}
    if ablation:
        with (directory / "epoch_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        epochs = [int(row["epoch"]) for row in rows]
        if epochs not in (list(range(100)), list(range(1, 101))):
            raise ValueError(f"Expected 100 consecutive epochs in {directory}")
        for name, field in (("Validation OA AULC", "val_overall_accuracy"), ("Validation macro F1 AULC", "val_f1_score")):
            result[name] = mean(score(row[field]) for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_pattern", help="Run directory path containing the literal placeholder {seed}")
    parser.add_argument("--protocol", choices=("comparison", "ablation"), default="comparison")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1234, 1235, 1236, 1237, 1238])
    args = parser.parse_args()
    if "{seed}" not in args.run_pattern:
        parser.error("The directory pattern must contain {seed}.")
    ablation = args.protocol == "ablation"
    seeds = args.seeds
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        parser.error("Provide at least two distinct seeds.")
    runs = [evaluate(Path(args.run_pattern.replace("{seed}", str(seed))), seed, ablation) for seed in seeds]
    print("metric,n,mean_percent,sample_std_percentage_points")
    for name in runs[0]:
        values = [100 * run[name] for run in runs]
        print(f"{name},{len(values)},{mean(values):.6f},{stdev(values):.6f}")


if __name__ == "__main__":
    main()


