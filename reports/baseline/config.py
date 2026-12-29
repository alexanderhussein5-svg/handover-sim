"""The ONLY place where numbers live. Change a value here and everything follows."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
DB_PATH = DATA_DIR / "telemetry.db"

# --- sampling and windows ---
DT = 0.1            # seconds per sample (10 Hz)
T_TRIAL = 60.0      # seconds per trial
N_WIN = 10          # feature window, in samples

# --- simulator presets ---
# "v1" reproduces the first simulator exactly. "v2" is the more realistic one (default).
# Pick one without editing code:   set HANDOVER_SIM=v1   (PowerShell: $env:HANDOVER_SIM="v1")
import os
SIM_PRESET = os.environ.get("HANDOVER_SIM", "v2")

SIM_PRESETS = {
    "v1": dict(
        MOBILITY="walk", R_MAX=1.4, SPEED_SCALE=5.0,                 # receiver wanders to 1.4 m (coverage ends near 1.0 m)
        BLOCK_MEAN_GAP_S=15.0, BLOCK_DUR=("uniform", 0.5, 3.0),
        BLOCK_MIX=((1.0, (0.0, 0.2)),), BLOCK_RAMP=(2, 5),           # every blockage is (almost) total
        TILT_STD_DEG=0.0, TILT_CORR=0.97, SENSOR_NOISE=0.02, SHOT_NOISE=0.0,
        AP_DISTANCE=3.0, WIFI_R_COUPLING=1.0, WIFI_SHADOW_STD=0.8,
        WIFI_FADE_GAP_S=None, WIFI_FADE_DUR_S=(1.0, 4.0), WIFI_FADE_DEPTH_DB=(15.0, 30.0),
    ),
    "v2": dict(
        MOBILITY="ou", R_MAX=1.4, SPEED_SCALE=5.0,                   # smooth wandering around the middle of the cell
        MOB_CENTER=0.45, MOB_DAMP=1.2, MOB_STIFF=0.5, MOB_NOISE=0.31,
        BLOCK_MEAN_GAP_S=20.0, BLOCK_DUR=("lognormal", 1.2, 0.6, 0.3, 5.0),   # median 1.2 s, clipped to 0.3-5 s
        BLOCK_MIX=((0.6, (0.0, 0.2)), (0.4, (0.35, 0.75))),          # 60% deep, 40% partial (hand, bag, partial shadow)
        BLOCK_RAMP=(1, 9),                                            # from sudden (0.1 s) to slow (0.8 s)
        TILT_STD_DEG=8.0, TILT_CORR=0.98, SENSOR_NOISE=0.02, SHOT_NOISE=0.01,
        AP_DISTANCE=6.0, WIFI_R_COUPLING=0.5, WIFI_SHADOW_STD=0.9,   # Wi-Fi only weakly tied to position
        WIFI_FADE_GAP_S=40.0, WIFI_FADE_DUR_S=(1.0, 4.0), WIFI_FADE_DEPTH_DB=(15.0, 30.0),   # independent Wi-Fi fades
    ),
}
globals().update(SIM_PRESETS[SIM_PRESET])
WIFI_MIN = -72.0        # Wi-Fi below this (true RSSI) is unusable
WIFI_GATE = -69.0       # strategies A and C only switch to Wi-Fi if the measured RSSI is above this

# --- the definition of "failure" (placeholders: tune after pilot measurements) ---
THR = 0.25          # usable-link threshold, normalised optical level (1.0 = directly under the LED)
H = 5               # prediction horizon in samples (5 * DT = 0.5 s)
K = 2               # a failure must last at least K consecutive samples

# --- experiment ---
N_TRIALS = 300
SEED = 0
TEST_FRAC = 0.2     # fraction of whole trials held out for the final test
CV_FOLDS = 5

# Features the receiver can really observe. Never add truth columns (true_opt, r, blocked) here.
FEATURES = ["opt", "amb", "wifi", "opt_mean", "opt_std", "opt_min", "opt_max",
            "opt_slope", "sar", "wifi_mean"]

# ============ stage 2: system model and strategies (placeholders until pilot measurements) ============
# --- how a switch behaves; identical for every strategy so the comparison is fair ---
SW_DELAY = 2            # samples of outage while switching links (0.2 s)
PP_WINDOW = 30          # a switch within this many samples of the previous one counts as ping-pong (3 s)
FA_WINDOW = 20          # an alarm is false if no failure starts within this many samples (2 s)
LEAD_CAP = 50           # lead time is capped at 5 s (when the system was already on Wi-Fi long before)

# --- strategy A: loss-triggered ---
LOSS_HOLD = 3           # samples below THR before switching to Wi-Fi
BACK_LEVEL = 0.35       # optical level that counts as 'recovered'
BACK_HOLD = 10          # samples above BACK_LEVEL before returning to optical

# --- strategy B: event-triggered (A5-style: serving weak AND neighbour strong), hysteresis, time-to-trigger ---
EV_T1 = 0.40            # serving (optical) threshold
EV_HYS = 0.05           # optical hysteresis: enter below T1 - HYS, leave above T1 + HYS
EV_T2 = -65.0           # neighbour (Wi-Fi) threshold, dBm
EV_HYS_DB = 1.0
EV_TTT = 3              # time-to-trigger, samples
EV_TTT_BACK = 10

# --- strategy C: ML predictor ---
ML_P_OFF = 0.2          # return to optical only when the predicted failure probability is below this
ML_HOLD = 1             # samples above the probability threshold before switching
THRESHOLD_GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]

# --- parameter grids used to tune strategies A and B on the TRAINING trials (ML tunes its threshold the same way) ---
LOSS_GRID = dict(hold=[1, 2, 3, 5], back_hold=[5, 10, 20])
EVENT_GRID = dict(t1=[0.25, 0.30, 0.35, 0.40, 0.50], ttt=[1, 2, 3, 5])
ML_RETURN_GRID = dict(p_off=[0.05, 0.1, 0.2, 0.4], back_hold=[3, 5, 10], p_on=[0.9])   # return settings tuned first, then the alarm threshold
