"""Simulate trials -> features -> labels -> SQLite.   Run from the project root:
    python scripts/generate_data.py [--trials 300]"""
import argparse
from handover.config import N_TRIALS, SEED, SIM_PRESET
from handover.sim.generator import make_dataset
from handover.features.build import add_features
from handover.features.labels import add_labels
from handover.storage import db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    df = add_labels(add_features(make_dataset(args.trials, args.seed)))
    conn = db.connect()
    db.write_samples(conn, df, source="sim")
    db.set_meta(conn, "sim_preset", SIM_PRESET)
    usable = df[df["usable"] == 1].dropna(subset=["opt_slope"])
    print(f"simulator preset: {SIM_PRESET}")
    print(f"wrote {len(df)} samples from {args.trials} trials to the database")
    print(f"usable rows: {len(usable)}, positive rate: {usable['y'].mean():.1%}")


if __name__ == "__main__":
    main()
