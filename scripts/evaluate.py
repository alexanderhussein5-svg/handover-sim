"""Compare the three strategies on held-out trials, tune the ML threshold on TRAINING trials only,
run the feature ablation, and store everything for the dashboard.   python scripts/evaluate.py"""
import json
from datetime import datetime
import joblib
import pandas as pd
from handover import config as C
from handover.storage import db
from handover.ml.train import load_xy
from handover.evaluation.compare import trials_from_df, evaluate, ml_curve, pick_threshold, tune, expand
from handover.evaluation.ablation import drop_one

METRICS = ["early_rate", "carried_rate", "late_rate", "missed_rate", "lead_time_s", "false_alarms_per_hour",
           "ping_pong_per_hour", "outage_s_per_hour", "switches_per_hour", "time_on_wifi_frac"]


def main():
    conn = db.connect()
    df = db.read_samples(conn, "sim")
    split_file = C.MODEL_DIR / "split.json"
    if df.empty or not split_file.exists():
        raise SystemExit("Run first: python scripts/generate_data.py  and  python scripts/train_models.py")
    split = json.loads(split_file.read_text())
    train = df[df["trial"].isin(split["train"])].reset_index(drop=True)
    test = df[df["trial"].isin(split["test"])].reset_index(drop=True)
    models = {n: joblib.load(C.MODEL_DIR / f"{n}.joblib") for n in ("logreg", "tree", "boosting")}
    run = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows, system = [], {}

    # every strategy is tuned on TRAINING trials to minimise outage, then scored once on the held-out test trials
    tr_plain, te_plain = trials_from_df(train), trials_from_df(test)
    tuned = {}
    for name, grid in (("A_loss", expand(**C.LOSS_GRID)), ("B_event", expand(**C.EVENT_GRID))):
        tuned[name] = tune(name, tr_plain, grid)
        system[name] = evaluate(name, te_plain, **tuned[name])
    for mname, model in models.items():
        tr, te = trials_from_df(train, model), trials_from_df(test, model)
        ret = tune("C_ml", tr, expand(**C.ML_RETURN_GRID))            # when to come back to optical
        ret = {k: v for k, v in ret.items() if k != "p_on"}
        cur_tr, cur_te = ml_curve(tr, **ret), ml_curve(te, **ret)
        p_on = pick_threshold(cur_tr)
        tuned[f"C_ml_{mname}"] = {"p_on": p_on, **ret}
        system[f"C_ml_{mname}"] = {**evaluate("C_ml", te, p_on=p_on, **ret), "p_on": p_on}
        db.write_curve(conn, mname, "train", cur_tr)
        db.write_curve(conn, mname, "test", cur_te)
        db.write_predictions(conn, mname, te)

    for name, m in system.items():
        for k in METRICS + ["p_on"]:
            if k in m:
                rows.append({"split": "system", "model": name, "metric": k, "value": float(m[k])})

    # feature ablation on the training/test trials
    X_tr, y_tr, _ = load_xy(train)
    X_te, y_te, _ = load_xy(test)
    ab = drop_one(X_tr, y_tr, X_te, y_te)
    for r in ab.itertuples():
        rows.append({"split": "ablation", "model": r.model, "metric": f"removed:{r.removed}", "value": float(r.pr_auc)})

    # logistic-regression weights (standardised features), for the model-insights page
    exp = json.loads((C.MODEL_DIR / "logreg_export.json").read_text())
    for f, c in zip(exp["features"], exp["coef"]):
        rows.append({"split": "coef", "model": "logreg", "metric": f, "value": float(c)})

    for name, params in tuned.items():
        for k, v in params.items():
            rows.append({"split": "tuned", "model": name, "metric": k, "value": float(v)})
    db.write_results(conn, run, rows)

    table = pd.DataFrame(system).T
    cols = ["p_on"] + METRICS
    print(f"\nHeld-out test: {len(split['test'])} trials = {table.loc['A_loss'].get('hours', 0):.1f} h of simulated time")
    pd.set_option("display.width", 200)
    print("settings tuned on training trials (lowest outage):", {k: v for k, v in tuned.items()}, "\n")
    print(table[[c for c in cols if c in table.columns]].round(3).to_string())
    full = ab[ab.removed == "(none)"].set_index("model")["pr_auc"]
    worst = ab[ab.removed != "(none)"].sort_values("delta").groupby("model").head(3)
    print("\nAblation (PR-AUC drop when a feature is removed; biggest 3 per model):")
    print(worst.assign(full=worst["model"].map(full)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
