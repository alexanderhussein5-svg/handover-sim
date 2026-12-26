import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from handover.ml.export import predict_proba_manual
import handover.ml.export as ex


def test_manual_logreg_matches_sklearn(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "FEATURES", [f"f{i}" for i in range(3)])
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3)); y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.5, 200) > 0).astype(int)
    pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    payload = ex.export_logreg(pipe, tmp_path / "w.json")
    for row in X[:20]:
        assert abs(predict_proba_manual(payload, row) - pipe.predict_proba([row])[0, 1]) < 1e-9
