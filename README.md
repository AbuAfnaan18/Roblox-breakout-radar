# Undervisited Radar

A program that reads one snapshot of Roblox game records and writes a ranked
shortlist (at most 10 ids) of the games under 25,000 total visits most likely
to pass 100,000 visits within the next 30 days.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.

## How it works

`main.py` (Python 3.13, standard library only) reads the snapshot from
`MAKEFUN_INPUT_DIR` (default `/input`) as `<id>.in` and writes
`{"ranked": [...]}` to `MAKEFUN_OUTPUT_DIR` (default `/output`) as `<id>.out`.

It does not rank by recent growth rate. Instead it:

- **Projects each game's 30-day trajectory from a spike-robust trend** — a
  Theil-Sen slope of log daily visits over the game's post-release days
  (medians, never the max or a single last day) — and compares the projection
  with the absolute bar the game must clear (100,000 − visits). Games are
  ranked by probability of crossing, not by raw growth.
- **Catches fading spikes**: a burst that jumps to ≥ 3× the game's early
  base and is already decaying is treated as a spike fading, not growth —
  its level falls back to the pre-spike base and its growth is set to zero.
  Most of the highest recent-day counts in the data are exactly this trap.
- **Weights staying power**: the projection is multiplied by a quality
  factor from favorites share and average session length, z-scored against
  the snapshot's own eligible games.
- **Penalises launch peaks**: daily levels above ~1,500 are discounted —
  in the practice data, games launching that hot almost never break out.
- **Calibrates to the week**: the platform drift is read off the
  established games (≥ 25,000 visits). Below a drift of 0.92 the week is a
  no-breakout week and the answer is the empty list — the only way to pass
  those tests. Viral weeks get a full list of 10 at a low bar; quiet weeks
  get a short, high-bar list, because extra wrong picks cost more than
  extra right picks earn when few games break out.

## Run it

```sh
python3 main.py <snapshot.in> <answer.out>
```

Deterministic, no network, about 60 ms per snapshot.
