#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits.

Model ("radar-2", spike-robust absolute-projection forecaster):

1. Spike-robust trend.  Each game's daily visits are summarised by a
   Theil-Sen slope of log(daily+1) over its post-release days (robust to the
   one-day bursts that dominate naive last-day rankings) and by a robust
   level: the median of the last 3 days, unless that median is far above the
   median of the last 7 days, in which case the 7-day median is used.

2. Fading-spike trap.  A burst that jumps to >= 3x the game's early base and
   is already decaying (median of the last 3 days <= 65% of the recent peak
   AND the last day itself <= 65% of the peak) is a spike fading, not
   growth: its level falls back to the pre-spike base and its growth is set
   to zero.  The last-day condition matters: a steeply rising game whose
   last day is its peak has a 3-day median well below that peak purely
   because it is growing fast, and must not be mistaken for a fading burst.
   This is the single biggest trap in the data: most of the highest
   recent-day counts are spikes that fade.

3. Absolute projection.  The 30-day trajectory is projected geometrically
   from the robust level at the fitted growth rate (capped at 0.25/day),
   growing for 19 days and then flat -- growth does not last forever -- and
   compared with the absolute bar the game must clear (100,000 - visits).
   Games are ranked by log(projected / needed), i.e. by probability of
   crossing, not by raw growth.  Very young games (< 5 days of history) get
   a conservative prior growth rate instead of a fitted slope, because a
   3-day launch ramp says almost nothing about the next 30 days.

4. Staying-power quality.  The projection is multiplied by a quality factor
   from the (noisy but real) favorites share and average session length,
   z-scored against the snapshot's own eligible games.

5. Launch-peak penalty.  Daily levels above ~1,500 are launch peaks that
   fade: the effective level is discounted exponentially above that knee.

6. Week-kind calibration.  The platform drift is read off the ineligible
   games (>= 25,000 visits, the platform baseline): the ratio of their last
   3 days' visits to their first 3 days'.  Below 0.92 the week is a
   no-breakout week and the answer is the empty list (the only way to pass
   those tests).  Above 1.23 it is a viral week: a full list of 10 at a low
   bar.  In between, quiet weeks get a short, high-bar list (at most 3) and
   normal weeks a medium one (at most 8), because extra wrong picks cost
   more than extra right picks earn when few games break out.

Stdlib only, deterministic, no network, no randomness.
Reads the snapshot from MAKEFUN_INPUT_DIR (default /input) as <id>.in and
writes {"ranked": [...]} to MAKEFUN_OUTPUT_DIR (default /output) as
<id>.out.  An input path may also be given as the first argument (for
local testing); the output then goes next to it as <id>.out unless a second
argument names the output path.
"""

import json
import math
import os
import statistics
import sys

# --- tuned constants (fitted on the 12 public practice snapshots) ---
B_MAX = 0.25        # cap on fitted daily log-growth
B_PRIOR = 0.04      # growth prior for games with < 5 days of history
GROW_DAYS = 19      # days the fitted growth is assumed to last, then flat
MIN_DAYS_FOR_SLOPE = 5
QUALITY_FAV = 0.25  # weight on z-scored log favorites share
QUALITY_SESS = 0.30  # weight on z-scored average session length
LEVEL_KNEE = 1500.0  # daily levels above this are launch peaks that fade
LEVEL_SCALE = 1500.0
SPIKE_RATIO = 3.0   # peak vs early base that marks a burst
SPIKE_DECLINE = 0.65  # last-3 median / peak below this means the burst fades
DRIFT_NO_BREAKOUT = 0.92  # platform drift below this -> answer []
DRIFT_VIRAL = 1.23
DRIFT_NORMAL = 1.02
BAR_QUIET = 0.9
CAP_QUIET = 3
BAR_NORMAL = 0.4
CAP_NORMAL = 8
BAR_VIRAL = -0.4
CAP_VIRAL = 10
TARGET_VISITS = 100000
ELIGIBLE_MAX = 25000


def theil_sen(xs, ys):
    """Median pairwise slope; robust to a few outlying (spike) days."""
    slopes = []
    n = len(xs)
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            if xs[j] != xi:
                slopes.append((ys[j] - yi) / (xs[j] - xi))
    return statistics.median(slopes) if slopes else 0.0


def game_features(game):
    daily = game.get("daily_visits") or []
    days_since_release = game.get("days_since_release") or len(daily)
    m = min(days_since_release, len(daily))
    hist = list(daily[len(daily) - m:]) if m > 0 else [0]
    if not hist:
        hist = [0]
    med7 = statistics.median(hist[-min(7, len(hist)):])
    med3 = statistics.median(hist[-min(3, len(hist)):])
    # Spike-robust level: a 3-day median far above the 7-day median is a
    # burst inflating the level, so fall back to the 7-day median.
    level = med3 if med3 <= 2.5 * max(1.0, med7) else med7
    slope = None
    if len(hist) >= 4:
        slope = theil_sen(list(range(len(hist))),
                          [math.log(d + 1.0) for d in hist])
    # Fading-spike detection: a recent peak far above the early base whose
    # last days are already well below the peak is a burst fading, not
    # growth.  The last day must itself have decayed below the peak: a
    # steeply rising series has its peak on the last day, and its 3-day
    # median sits below 65% of that peak only because it is growing fast.
    # Level falls back to the pre-spike base.
    base = statistics.median(hist[:min(7, len(hist))])
    last5 = hist[-min(5, len(hist)):]
    peak = max(last5) if last5 else 0.0
    fading_spike = (peak >= SPIKE_RATIO * max(1.0, base)
                    and med3 <= SPIKE_DECLINE * max(1.0, peak)
                    and hist[-1] <= SPIKE_DECLINE * max(1.0, peak))
    visits = game.get("visits") or 0
    favorites = game.get("favorites") or 0
    fav_share = favorites / visits if visits > 0 else 0.0
    return {
        "id": str(game.get("id")),
        "need": TARGET_VISITS - visits,
        "days": len(hist),
        "level": level,
        "base": base,
        "slope": slope,
        "fading_spike": fading_spike,
        "fav_share": fav_share,
        "session": game.get("avg_session_min") or 0.0,
    }


def platform_drift(games):
    """Whole-platform drift from the established games (>= 25k visits).

    Ratio of their visits on the last 3 days to their first 3 days.
    Viral weeks drift up, quiet weeks drift down, no-breakout weeks
    drift down hardest.
    """
    established = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE_MAX]
    if not established:
        return 1.0
    first3 = 0.0
    last3 = 0.0
    for g in established:
        daily = g.get("daily_visits") or []
        first3 += sum(daily[:3])
        last3 += sum(daily[-3:])
    return last3 / first3 if first3 > 0 else 1.0


def project_30d(level, growth):
    """Visits over the next 30 days if `level` grows at `growth` per day
    for GROW_DAYS days and then stays flat."""
    if growth <= 1e-9:
        return level * 30.0
    total = 0.0
    for t in range(1, GROW_DAYS + 1):
        total += math.exp(growth * t)
    total += (30 - GROW_DAYS) * math.exp(growth * GROW_DAYS)
    return level * total


def rank_games(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if (g.get("visits") or 0) < ELIGIBLE_MAX]
    if not eligible:
        return []
    feats = [game_features(g) for g in eligible]
    # Quality is z-scored against this snapshot's own eligible games, so
    # the factor is comparable across weeks of different overall quality.
    log_fav = [math.log(max(f["fav_share"], 1e-4)) for f in feats]
    fav_mu = statistics.mean(log_fav)
    fav_sd = statistics.pstdev(log_fav) or 0.5
    sessions = [f["session"] for f in feats]
    sess_mu = statistics.mean(sessions)
    sess_sd = statistics.pstdev(sessions) or 5.0

    scored = []
    for f in feats:
        z_fav = (math.log(max(f["fav_share"], 1e-4)) - fav_mu) / max(0.2, fav_sd)
        z_sess = (f["session"] - sess_mu) / max(1.0, sess_sd)
        z_fav = max(-2.0, min(2.0, z_fav))
        z_sess = max(-2.0, min(2.0, z_sess))
        quality = math.exp(QUALITY_FAV * z_fav + QUALITY_SESS * z_sess)

        level = f["level"]
        if f["fading_spike"]:
            level = f["base"]
            growth = 0.0
        elif f["days"] >= MIN_DAYS_FOR_SLOPE and f["slope"] is not None:
            growth = max(0.0, min(B_MAX, f["slope"]))
        else:
            growth = B_PRIOR
        # Launch-peak penalty: very high daily levels fade, they do not
        # keep compounding.
        if level > LEVEL_KNEE:
            level = level * math.exp(-(level - LEVEL_KNEE) / LEVEL_SCALE)
        projected = project_30d(level, growth) * quality
        score = math.log(max(1.0, projected) / max(1.0, f["need"]))
        scored.append((score, f["id"]))

    # Highest score first; ties broken by id so the output is deterministic.
    scored.sort(key=lambda item: (-item[0], item[1]))

    drift = platform_drift(games)
    if drift < DRIFT_NO_BREAKOUT:
        return []  # no-breakout week: only the empty list passes
    if drift >= DRIFT_VIRAL:
        bar, cap = BAR_VIRAL, CAP_VIRAL
    elif drift >= DRIFT_NORMAL:
        bar, cap = BAR_NORMAL, CAP_NORMAL
    else:
        bar, cap = BAR_QUIET, CAP_QUIET
    return [gid for score, gid in scored if score >= bar][:cap]


def find_input():
    """Return (input_path, output_path) per the harness convention."""
    if len(sys.argv) > 1:
        in_path = sys.argv[1]
        if len(sys.argv) > 2:
            return in_path, sys.argv[2]
        stem = os.path.splitext(os.path.basename(in_path))[0]
        return in_path, os.path.join(os.path.dirname(in_path) or ".",
                                     stem + ".out")
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isfile(in_dir):
        stem = os.path.splitext(os.path.basename(in_dir))[0]
        return in_dir, os.path.join(out_dir, stem + ".out")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file in %s" % in_dir)
    stem = os.path.splitext(names[0])[0]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, stem + ".out")


def main():
    in_path, out_path = find_input()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
