"""Compare scalar saturation predictions with a one-frame persistence baseline (stdlib)."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict

COLUMNS = ("experiment", "split", "frame", "saturation_t", "saturation_next", "prediction")
SPLITS = ("train", "validation", "test")


def scores(errors):
    return {"mse": math.fsum(d * d for d in errors) / len(errors),
            "mae": math.fsum(abs(d) for d in errors) / len(errors)}


def compare(stream, split="test"):
    reader = csv.DictReader(stream, strict=True)
    if not reader.fieldnames or sorted(reader.fieldnames) != sorted(COLUMNS):
        raise ValueError("CSV must contain exactly: " + ", ".join(COLUMNS))
    groups, assignments = defaultdict(dict), {}
    for row in reader:
        try:
            if None in row or None in row.values():
                raise ValueError("wrong number of columns")
            ident, part = row["experiment"].strip(), row["split"].strip()
            if not ident or part not in SPLITS:
                raise ValueError("missing experiment or invalid split")
            if assignments.setdefault(ident, part) != part:
                raise ValueError(f"experiment {ident!r} occurs in multiple splits")
            t = int(row["frame"])
            if t < 0 or t in groups[ident]:
                raise ValueError("negative or duplicate source frame")
            values = tuple(float(row[k]) for k in COLUMNS[3:])
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError("saturations and prediction must be finite fractions in [0,1]")
            groups[ident][t] = values
        except ValueError as exc:
            raise ValueError(f"line {reader.line_num}: {exc}") from exc

    result, all_model, all_base = {}, [], []
    for ident in sorted(groups):
        pairs = groups[ident]
        model, base = [], []
        for t, (s0, s1, pred) in pairs.items():
            if t+1 in pairs and not math.isclose(s1, pairs[t+1][0], rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"{ident}, frame {t+1}: inconsistent observed saturation")
            model.append(pred - s1)
            base.append(s0 - s1)
        if assignments[ident] == split:
            result[ident] = {"n": len(pairs), "model": scores(model), "persistence": scores(base)}
            all_model.extend(model)
            all_base.extend(base)
    if not result:
        raise ValueError(f"no observations in split {split!r}")
    micro = {"model": scores(all_model), "persistence": scores(all_base)}
    macro = {method: {key: math.fsum(x[method][key] for x in result.values()) / len(result)
                      for key in ("mse", "mae")} for method in micro}
    return {"split": split, "n_steps": len(all_base), "n_experiments": len(result),
            "per_experiment": result, "micro_by_step": micro, "macro_by_experiment": macro}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="one row per experiment and adjacent-frame prediction")
    parser.add_argument("--split", choices=SPLITS, default="test")
    args = parser.parse_args()
    try:
        with open(args.csv, encoding="utf-8-sig", newline="") as f:
            result = compare(f, args.split)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
