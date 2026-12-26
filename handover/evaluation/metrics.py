"""Per-trial counts, then summed over trials and normalised per hour of simulated time."""
import numpy as np
from handover import config as C
from handover.evaluation.switching import link_timeline


def failure_events(true_opt, thr=C.THR, k=C.K):
    """(start, end_exclusive) of every run of at least k samples below the usable threshold."""
    below = np.asarray(true_opt) < thr
    events, i, n = [], 0, len(below)
    while i < n:
        if below[i]:
            j = i
            while j < n and below[j]:
                j += 1
            if j - i >= k:
                events.append((i, j))
            i = j
        else:
            i += 1
    return events


def trial_counts(true_opt, want_wifi, wifi_true=None):
    true_opt, want = np.asarray(true_opt), np.asarray(want_wifi, dtype=bool)
    link, decisions = link_timeline(want)
    events = failure_events(true_opt)
    n = len(want)
    below = true_opt < C.THR

    wifi_bad = np.asarray(wifi_true) < C.WIFI_MIN if wifi_true is not None else np.zeros(n, dtype=bool)
    outage = ((link == 0) & below) | (link == 2) | ((link == 1) & wifi_bad)    # optical dead, switching, or Wi-Fi in a fade
    # start index of the run of 'want Wi-Fi' that sample i belongs to
    run_start = np.zeros(n, dtype=int)
    for i in range(n):
        run_start[i] = (run_start[i - 1] if i > 0 and want[i - 1] else i) if want[i] else i

    early = carried = late = missed = 0
    leads = []
    prev_end = -1
    for s, e in events:
        if s > 0 and want[s - 1]:
            d = run_start[s - 1]                                  # when the current 'want Wi-Fi' run began
            if d < prev_end:
                carried += 1                                      # still on Wi-Fi from an earlier event: no new prediction
            else:
                early += 1                                        # a fresh alarm came before this failure began
                leads.append(min((s - d) * C.DT, C.LEAD_CAP * C.DT))
        elif want[s:e].any():                                     # switched, but only after the failure began
            late += 1
        else:
            missed += 1
        prev_end = e

    starts = np.array([s for s, _ in events], dtype=int)
    to_wifi = [d for d, tgt in decisions if tgt == 1]
    false_alarms = sum(1 for d in to_wifi
                       if not below[d] and not ((starts > d) & (starts <= d + C.FA_WINDOW)).any())
    # ping-pong = premature return: back to optical, then to Wi-Fi again within PP_WINDOW samples
    ping_pong = sum(1 for (a, ta), (b, tb) in zip(decisions, decisions[1:])
                    if ta == 0 and tb == 1 and b - a < C.PP_WINDOW)

    return {"samples": n, "failures": len(events), "early": early, "carried": carried, "late": late, "missed": missed,
            "lead_sum_s": float(np.sum(leads)), "alarms": len(to_wifi), "false_alarms": false_alarms,
            "switches": len(decisions), "ping_pong": ping_pong,
            "outage_samples": int(outage.sum()), "wifi_samples": int((link != 0).sum())}


def aggregate(per_trial):
    t = {k: sum(d[k] for d in per_trial) for k in per_trial[0]}
    hours = t["samples"] * C.DT / 3600.0
    f = max(t["failures"], 1)
    return {"hours": hours, "failures": t["failures"],
            "early_rate": t["early"] / f, "carried_rate": t["carried"] / f, "late_rate": t["late"] / f, "missed_rate": t["missed"] / f,
            "lead_time_s": t["lead_sum_s"] / t["early"] if t["early"] else float("nan"),
            "false_alarms_per_hour": t["false_alarms"] / hours,
            "switches_per_hour": t["switches"] / hours,
            "ping_pong_per_hour": t["ping_pong"] / hours,
            "outage_s_per_hour": t["outage_samples"] * C.DT / hours,
            "time_on_wifi_frac": t["wifi_samples"] / t["samples"]}
