"""LayerNorm diagnostic for a saved Transformer run (no training needed).

Rebuilds the model with the code in notebooks/01_transformer_classification.ipynb and the
run's config.json, loads results/<run>/model.weights.h5, and measures, for every
LayerNormalization layer, how much its input and output vary across 256 FordA test series
and all time steps. Also reports how much the predicted probability varies across the
whole test set. Writes results/<run>/layernorm_diagnostic.json.

Usage (from the repo root; needs tensorflow + keras, see requirements.txt):
    python scripts/layernorm_diagnostic.py transformer_baseline
"""
import json
import sys
from pathlib import Path

import numpy as np
import keras
from keras import layers

ROOT = Path(__file__).resolve().parent.parent
run = sys.argv[1] if len(sys.argv) > 1 else "transformer_baseline"
run_dir = ROOT / "results" / run

nb = json.loads((ROOT / "notebooks/01_transformer_classification.ipynb").read_text(encoding="utf-8"))
model_cell = next("".join(c["source"]) for c in nb["cells"]
                  if "def transformer_encoder(" in "".join(c["source"]))
config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))

data = np.loadtxt(keras.utils.get_file(
    "FordA_TEST.tsv", "https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/FordA_TEST.tsv"),
    delimiter="\t")
x_test, y_test = data[:, 1:].reshape(-1, data.shape[1] - 1, 1), data[:, 0].astype(int)
y_test[y_test == -1] = 0

# Build the model exactly as the notebook does
ns = {"keras": keras, "layers": layers, "CONFIG": config, "n_classes": 2, "x_train": x_test[:1]}
exec(model_cell.replace("model.summary()", ""), ns)
model = ns["model"]
model.load_weights(run_dir / "model.weights.h5")

ln_layers = [l for l in model.layers if isinstance(l, layers.LayerNormalization)]
probe = keras.Model(model.inputs, [t for l in ln_layers for t in (l.input, l.output)])
acts = probe.predict(x_test[:256], verbose=0)

rows = []
for k, layer in enumerate(ln_layers):
    a_in, a_out = np.asarray(acts[2 * k]), np.asarray(acts[2 * k + 1])
    rows.append({
        "layer": layer.name,
        "channels": int(a_in.shape[-1]),
        "input_std": float(a_in.std(axis=(0, 1)).max()),
        "output_std": float(a_out.std(axis=(0, 1)).max()),
        "beta_mean": float(np.asarray(layer.beta).mean()),
    })
    print(f"{layer.name:24s} channels={rows[-1]['channels']:<3d} input std={rows[-1]['input_std']:.4f} "
          f"output std={rows[-1]['output_std']:.2e}  (beta={rows[-1]['beta_mean']:+.5f})")

probs = model.predict(x_test, verbose=0)[:, 1]
acc = float(((probs > 0.5).astype(int) == y_test).mean())
print(f"P(class 1) over {len(probs)} test series: mean {probs.mean():.5f}, std {probs.std():.2e}; "
      f"test accuracy {acc:.4f}")

out = {"layers": rows, "pred_prob_mean": float(probs.mean()), "pred_prob_std": float(probs.std()),
       "test_accuracy": acc, "keras": keras.__version__}
(run_dir / "layernorm_diagnostic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Wrote", run_dir / "layernorm_diagnostic.json")
