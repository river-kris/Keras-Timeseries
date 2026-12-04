"""Collect results/<run>/metrics.json files into Markdown benchmark tables.

Usage (from the repo root):
    python scripts/collect_results.py            # print tables
    python scripts/collect_results.py --csv      # also write results/summary.csv

Runs named <config>_seed<N> are repeats of <config> with another seed; the seed
table averages them together with <config> itself.
"""
import csv
import json
import re
import statistics
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"

COLUMNS = {
    "transformer": [
        ("run_name", "Run"),
        ("test_accuracy", "Test acc"),
        ("test_loss", "Test loss"),
        ("best_val_accuracy", "Best val acc"),
        ("ln_output_std_max", "LayerNorm output std"),
        ("pred_prob_std", "Pred. prob. std"),
        ("best_epoch", "Best epoch"),
        ("epochs_run", "Epochs run"),
        ("params", "Params"),
        ("train_time_min", "Train time (min)"),
    ],
    "lstm": [
        ("run_name", "Run"),
        ("best_val_mse", "Val MSE"),
        ("best_val_mae", "Val MAE"),
        ("best_val_mae_degC", "Val MAE (°C)"),
        ("best_epoch", "Best epoch"),
        ("epochs_run", "Epochs run"),
        ("params", "Params"),
        ("train_time_min", "Train time (min)"),
    ],
}


def fmt(v):
    if isinstance(v, float):
        return f"{v:.2e}" if v and abs(v) < 1e-3 else f"{v:.4f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def load_runs():
    runs = []
    for path in sorted(RESULTS.glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        cfg_path = path.with_name("config.json")
        m["_config"] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        # Runs diagnosed afterwards with scripts/layernorm_diagnostic.py
        diag_path = path.with_name("layernorm_diagnostic.json")
        if diag_path.exists() and "pred_prob_std" not in m:
            d = json.loads(diag_path.read_text(encoding="utf-8"))
            if d["layers"]:  # empty for a model with 0 encoder blocks
                m["ln_output_std_max"] = max(r["output_std"] for r in d["layers"])
            m["pred_prob_std"] = d["pred_prob_std"]
        runs.append(m)
    # baseline first, then alphabetical
    runs.sort(key=lambda m: (m.get("model", ""), "baseline" not in m["run_name"], m["run_name"]))
    return runs


def table(runs, model):
    cols = COLUMNS[model]
    rows = [m for m in runs if m.get("model") == model]
    if not rows:
        return f"_No {model} runs in results/ yet._\n"
    lines = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for m in rows:
        lines.append("| " + " | ".join(fmt(m.get(k, "")) for k, _ in cols) + " |")
    return "\n".join(lines) + "\n"


def naive_table(runs):
    """Persistence baselines, taken from a run with the default 720-record window."""
    src = [m for m in runs if m.get("model") == "lstm" and "naive_last_val_mse" in m
           and m["_config"].get("past", 720) == 720]
    if not src:
        return "_No naive baselines yet (run an LSTM config with the updated notebook)._\n"
    m = src[0]
    lines = [
        "| Method | Val MSE | Val MAE (°C) |",
        "|---|---|---|",
        f"| Persistence (last input value) | {fmt(m['naive_last_val_mse'])} | {m['naive_last_val_mae_degC']:.2f} |",
    ]
    if "naive_24h_val_mse" in m:
        lines.append(f"| Daily persistence (24 h before target) | {fmt(m['naive_24h_val_mse'])} "
                     f"| {m['naive_24h_val_mae_degC']:.2f} |")
    return "\n".join(lines) + "\n"


def seed_table(runs):
    """Mean ± std over runs that differ only by a _seed<N> suffix."""
    groups = {}
    for m in runs:
        if m.get("model") == "lstm":
            groups.setdefault(re.sub(r"_seed\d+$", "", m["run_name"]), []).append(m)
    groups = {k: v for k, v in groups.items() if len(v) > 1}
    if not groups:
        return "_No seed repeats yet._\n"

    def mean_sd(vals, d):
        return f"{statistics.mean(vals):.{d}f} ± {statistics.stdev(vals):.{d}f}"

    lines = ["| Config | Seeds | Val MSE (mean ± std) | Val MAE °C (mean ± std) |", "|---|---|---|---|"]
    for name, rs in sorted(groups.items(), key=lambda kv: statistics.mean(r["best_val_mse"] for r in kv[1])):
        seeds = ", ".join(str(r["_config"].get("seed", "?")) for r in rs)
        lines.append(f"| {name} | {seeds} | {mean_sd([r['best_val_mse'] for r in rs], 4)} "
                     f"| {mean_sd([r['best_val_mae_degC'] for r in rs], 3)} |")
    return "\n".join(lines) + "\n"


def main():
    runs = load_runs()
    print("### Transformer classification (FordA)\n")
    print(table(runs, "transformer"))
    print("### LSTM forecasting (Jena Climate)\n")
    print(table(runs, "lstm"))
    print("### Naive forecasting baselines (Jena Climate, same validation windows)\n")
    print(naive_table(runs))
    print("### LSTM seed repeats\n")
    print(seed_table(runs))

    if "--csv" in sys.argv and runs:
        keys = sorted({k for m in runs for k in m if not k.startswith("_") and k != "confusion_matrix"})
        out = RESULTS / "summary.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(runs)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
