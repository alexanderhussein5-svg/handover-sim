# handover-sim

Predictive link switching in a hybrid optical / Wi-Fi network: **simulation stage** 
Stage 1 = simulator, features, labels, models. Stage 2 = strategies, metrics, comparison, ablation, dashboard.
**v2** = a more realistic simulator (default). The first simulator is still available as the `v1` preset.

## Run it (from the project root, in your Conda `dev` environment)

```
pip uninstall handover -y           # only if an older copy was installed from another folder
pip install -r requirements.txt
pip install -e .
pytest                              # everything should pass
python scripts/generate_data.py     # simulate trials -> features -> labels -> data/telemetry.db
python scripts/train_models.py      # trial-wise CV + held-out test, saves models/
python scripts/evaluate.py          # strategies A/B/C on held-out trials, ablation, results for the dashboard
streamlit run dashboard/app.py
```

Run every command from the project root. 

## Simulator presets

```
python scripts/generate_data.py                  # v2 (default)
$env:HANDOVER_SIM="v1"                           # PowerShell: switch to the first simulator (Linux/macOS: export HANDOVER_SIM=v1)
```

| | v1 | v2 |
|---|---|---|
| receiver motion | random walk out to 1.4 m (about 29% of the time outside coverage) | damped spring around the middle of the cell (about 2.5% outside coverage) |
| blockages | every one almost total, 0.5-3 s | 60% deep and 40% partial, lognormal duration (median 1.2 s), sudden to slow onset |
| receiver | always level | slowly varying tilt (about 8 degrees), signal-dependent noise |
| Wi-Fi | tied to the receiver position, never fails | weakly tied to position, independent 15-30 dB fades about every 40 s |

After switching preset, re-run `generate_data.py`, `train_models.py` and `evaluate.py`. An older database from a previous version is upgraded automatically (the simulated rows are simply regenerated).
Results from different presets must not be mixed; the dashboard home page shows which preset produced the data.

## What is where

| Folder | Job |
|---|---|
| `handover/config.py` | the only place with numbers: simulator settings, window, horizon H, persistence K, threshold, strategy parameters |
| `handover/sim/` | optical (Lambertian), Wi-Fi, mobility, blockage, trial generator |
| `handover/features/` | windowed features; outcome-based labels |
| `handover/ml/` | logreg / tree / boosting, trial-wise training, export of logreg weights for the board |
| `handover/strategies/` | A loss-triggered, B event-triggered (A5-style, hysteresis, time-to-trigger), C ML predictor; one `step()` interface |
| `handover/evaluation/` | switching model, metrics, comparison, ablation |
| `handover/storage/` | SQLite schema, read/write, dashboard queries |
| `dashboard/` | Streamlit: Live link, Strategy comparison, Model insights (reads the database only) |
| `scripts/` | thin entry points |

## How the comparison works

* The simulator gives the receiver a measured optical level, Wi-Fi RSSI, and (for the model) windowed features.
* Every strategy decides "switch to Wi-Fi now?" sample by sample, seeing only what a receiver can observe.
* One switching model for all strategies: a switch costs `SW_DELAY` samples of outage; Wi-Fi is assumed usable.
* Models are trained on training trials. Every strategy's main settings are then **tuned on the training trials** for the
  lowest outage (A: hold times; B: threshold and time-to-trigger; C: alarm threshold and return rule), using the same
  rule for all three. Everything is scored once on held-out trials.

## Metric definitions (all per hour of simulated time where noted)

* **Failure:** the true optical level is below `THR` for at least `K` consecutive samples.
* **Warned early:** a fresh alarm came before the failure began. **Lead time** = failure start minus alarm time (capped).
* **Still on Wi-Fi (carried):** the system was already on Wi-Fi from an earlier event; no new prediction, so no lead credit.
* **Late / missed:** switched only after the failure began / never switched during it.
* **False alarm:** a switch to Wi-Fi while the link was fine and no failure started within `FA_WINDOW`.
* **Ping-pong:** a return to optical followed by a switch to Wi-Fi again within `PP_WINDOW` (a premature return).
* **Outage:** samples on optical while the optical link has failed, plus samples spent switching.

## Known limitations (read before quoting any number)

* **All data is simulated.** Nothing here is a measured result until it is checked on the testbed.
* The results depend strongly on assumptions that are still placeholders: the cost of a switch (`SW_DELAY`), how often
  blockages and Wi-Fi fades happen, how sudden blockages are, the usable-link threshold, and the tuning grids.
  A good next step is a sensitivity study: vary these and see when prediction pays off.
* In v2 the optical link fails about 7% of the time and many blockages are sudden, which no model can predict from the
  past signal. Under the default settings, tuned rule-based switching has lower total outage than the ML predictor, while
  the ML predictor warns before many more failures. Report both, with the assumptions.
* Wi-Fi is modelled without load or handover of its own; the receiver always faces up (v1) or has only small tilt (v2);
  there is no field-of-view cutoff, no reflections, and a single transmitter.
* The numbers in `config.py` (THR, H, K, delays, noise, grids) are placeholders until pilot measurements exist.
* Ablation: optical features overlap, so removing one rarely hurts much. Read the ranking, not the size.
