"""Trial-wise CV on the training trials, one final test on held-out trials, results to the database.
    python scripts/train_models.py"""
from datetime import datetime
import pandas as pd
from handover.storage import db
from handover.ml.train import load_xy, split_trials, cross_validate, fit_and_evaluate, save_split
from handover.ml.export import export_logreg


def main():
    conn = db.connect()
    df = db.read_samples(conn, "sim")
    if df.empty:
        raise SystemExit("No simulated data yet. Run: python scripts/generate_data.py")
    train_ids, test_ids = split_trials(df["trial"].unique())
    save_split(train_ids, test_ids)
    X_tr, y_tr, g_tr = load_xy(df[df["trial"].isin(train_ids)])
    X_te, y_te, _ = load_xy(df[df["trial"].isin(test_ids)])
    print(f"train: {len(train_ids)} trials, {len(X_tr)} rows | test: {len(test_ids)} trials, {len(X_te)} rows")

    rows = cross_validate(X_tr, y_tr, g_tr)
    fitted, test_rows = fit_and_evaluate(X_tr, y_tr, X_te, y_te)
    rows += test_rows
    export_logreg(fitted["logreg"])
    db.write_results(conn, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), rows)

    table = pd.DataFrame(rows)
    table = table[~table["metric"].str.endswith("_std")]
    print(table.pivot_table(index=["split", "model"], columns="metric", values="value").round(3).to_string())
    print("saved: models/*.joblib, models/split.json, models/logreg_export.json")


if __name__ == "__main__":
    main()
