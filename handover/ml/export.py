"""Export logistic regression as plain numbers, ready to paste into the ESP32 script later."""
import json
import numpy as np
from handover.config import FEATURES, MODEL_DIR


def export_logreg(pipe, path=MODEL_DIR / "logreg_export.json"):
    scaler = pipe.named_steps["standardscaler"]
    clf = pipe.named_steps["logisticregression"]
    payload = {"features": FEATURES, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
               "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}
    path.write_text(json.dumps(payload, indent=2))
    return payload


def predict_proba_manual(payload, x):
    """What the board will compute: standardise, weighted sum, sigmoid. Pure Python, no numpy needed."""
    z = payload["intercept"]
    for xi, m, s, c in zip(x, payload["mean"], payload["scale"], payload["coef"]):
        z += c * (xi - m) / s
    return 1.0 / (1.0 + np.exp(-z))
