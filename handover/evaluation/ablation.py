"""Retrain with each feature removed; the drop in PR-AUC shows how much that feature mattered."""
import pandas as pd
from sklearn.metrics import average_precision_score
from handover.config import FEATURES
from handover.ml.models import get_models


def _pr_auc(model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    return float(average_precision_score(y_te, model.predict_proba(X_te)[:, 1]))


def drop_one(X_tr, y_tr, X_te, y_te, models=("logreg", "tree")):
    rows = []
    for name in models:
        full = _pr_auc(get_models()[name], X_tr, y_tr, X_te, y_te)
        rows.append({"model": name, "removed": "(none)", "pr_auc": full, "delta": 0.0})
        for f in FEATURES:
            keep = [c for c in FEATURES if c != f]
            v = _pr_auc(get_models()[name], X_tr[keep], y_tr, X_te[keep], y_te)
            rows.append({"model": name, "removed": f, "pr_auc": v, "delta": v - full})
    return pd.DataFrame(rows)
