"""Summarize manuscript tasks from one or more Slurm array directories."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

from manuscript import BASELINE, DATASETS, HYBRID


def summarize(roots):
    results = defaultdict(dict)
    incomplete = []
    protocols = {}
    for root in roots:
        for case_path in sorted((*root.glob("*/case.json"), *root.glob("*/*/case.json"))):
            metadata = json.loads(case_path.read_text())
            directory = case_path.parent
            metrics_path = directory / "replication_metrics.json"
            if not metrics_path.exists():
                incomplete.append(str(directory))
                continue

            case = {**metadata["case"], "epochs": metadata.get("epochs", 200)}
            seed = case.pop("seed")
            key = tuple(sorted(case.items()))
            if seed in results[key]:
                raise ValueError(f"Duplicate completed case for seed {seed}: {dict(key)}")
            metrics = json.loads(metrics_path.read_text())
            folds = metrics["folds"]
            split_ids = sorted(fold["split"] for fold in folds)
            if not split_ids or len(set(split_ids)) != len(split_ids):
                raise ValueError(f"{metrics_path}: expected nonempty, unique folds")
            protocol = {field: value for field, value in metrics.items() if field != "folds"}
            protocol["split_ids"] = split_ids
            if "split_fingerprints" in protocol and set(protocol["split_fingerprints"]) != set(split_ids):
                raise ValueError(f"{metrics_path}: fold IDs do not match the recorded split protocol")
            if protocols.setdefault(key, protocol) != protocol:
                raise ValueError(f"{metrics_path}: incompatible data, folds, or metrics for {dict(key)}")
            profiling = directory / "profile.json"
            results[key][seed] = (
                [fold["f1_macro"] for fold in metrics["folds"]],
                set(metadata["studies"]),
                json.loads(profiling.read_text()) if profiling.exists() else None,
                metrics["classes"],
            )

    rows = []
    headline = defaultdict(dict)
    headline_architectures = set()
    for key, seeds in sorted(results.items()):
        case = dict(key)
        per_seed = {seed: mean(record[0]) for seed, record in sorted(seeds.items())}
        pooled = [fold for record in seeds.values() for fold in record[0]]
        studies = sorted(set.union(*(record[1] for record in seeds.values())))
        row = {
            **case,
            "studies": studies,
            "macro_f1_by_seed": per_seed,
            "macro_f1_mean": mean(per_seed.values()),
            "macro_f1_seed_sd": stdev(per_seed.values()) if len(per_seed) > 1 else None,
            "macro_f1_pooled_fold_sd": stdev(pooled) if len(pooled) > 1 else None,
            "profile": next((record[2] for record in seeds.values() if record[2]), None),
            "classes": next(iter(seeds.values()))[3],
        }
        rows.append(row)
        if "headline" in studies and case["epochs"] == 200:
            headline_architectures.add((case["model"], case["dim"]))
            modules = (case["embedding"], case["mixer"], case["classifier"])
            headline[case["dataset"]][modules] = (per_seed, protocols[key])

    if len(headline_architectures) > 1:
        raise ValueError("Report the headline results for each MLP-HAR architecture and width separately.")

    gains = {}
    for dataset, variants in headline.items():
        if BASELINE in variants and HYBRID in variants:
            baseline, baseline_protocol = variants[BASELINE]
            hybrid, hybrid_protocol = variants[HYBRID]
            if baseline_protocol != hybrid_protocol:
                raise ValueError(f"{dataset}: headline models used incompatible data or metric protocols")
            matched = sorted(baseline.keys() & hybrid.keys())
            if matched:
                base_mean = mean(baseline[seed] for seed in matched)
                delta = mean(hybrid[seed] for seed in matched) - base_mean
                gains[dataset] = {
                    "matched_seeds": matched,
                    "relative_percent": 100 * delta / base_mean if base_mean else None,
                    "absolute_percentage_points": 100 * delta,
                }
    full_headline = set(gains) == set(DATASETS) and all(
        gain["matched_seeds"] == list(range(1, 6)) and gain["relative_percent"] is not None
        for gain in gains.values()
    )
    return {
        "completed_tasks": sum(map(len, results.values())),
        "incomplete_started_tasks": incomplete,
        "headline_by_dataset": gains,
        "headline_mean_relative_gain_percent": (
            mean(gain["relative_percent"] for gain in gains.values()) if full_headline else None
        ),
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("array_directories", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.array_directories:
        if not path.is_dir():
            parser.error(f"Array directory does not exist: {path}")
    print(json.dumps(summarize(args.array_directories), indent=2))
