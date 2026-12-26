import json
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from handover.config import FEATURES, MODEL_DIR, TEST_FRAC, CV_FOLDS, SEED
from handover.ml.models import get_models


def load_xy(df):
    """Only rows where the link still works and all features exist (the first window is incomplete)."""
    d = df[df["usable"] == 1].dropna(subset=FEATURES)
    return d[FEATURES], d["y"], d["trial"]


def split_trials(trial_ids, test_frac=TEST_FRAC, seed=SEED):
    """Hold out WHOLE trials for the final test."""
    ids = np.array(sorted(set(trial_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_test = max(1, int(round(len(ids) * test_frac)))
    return sorted(ids[n_test:].tolist()), sorted(ids[:n_test].tolist())


def score(y_true, prob, threshold=0.5):
    pred = prob >= threshold
    return {"pr_auc": average_precision_score(y_true, prob),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0)}


def cross_validate(X, y, groups, folds=CV_FOLDS):
    """Trial-wise cross-validation. Returns rows: split='cv', mean over folds."""
    acc = {name: [] for name in get_models()}
    for tr, te in GroupKFold(folds).split(X, y, groups):
        for name, model in get_models().items():
            model.fit(X.iloc[tr], y.iloc[tr])
            acc[name].append(score(y.iloc[te], model.predict_proba(X.iloc[te])[:, 1]))
    rows = []
    for name, folds_scores in acc.items():
        for metric in folds_scores[0]:
            vals = [f[metric] for f in folds_scores]
            rows.append({"split": "cv", "model": name, "metric": metric, "value": float(np.mean(vals))})
            rows.append({"split": "cv", "model": name, "metric": metric + "_std", "value": float(np.std(vals))})
    return rows


def fit_and_evaluate(X_tr, y_tr, X_te, y_te):
    """Fit on the training trials, save, and score once on the held-out test trials."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fitted, rows = {}, []
    for name, model in get_models().items():
        model.fit(X_tr, y_tr)
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
        fitted[name] = model
        for metric, v in score(y_te, model.predict_proba(X_te)[:, 1]).items():
            rows.append({"split": "test", "model": name, "metric": metric, "value": float(v)})
    return fitted, rows


def save_split(train_ids, test_ids):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "split.json").write_text(json.dumps({"train": train_ids, "test": test_ids}))
