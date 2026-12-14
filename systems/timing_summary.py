# owner: Janice Adams
"""Summarize systems/timing/clean_timing.csv into the numbers of the paper's cost section (plain pandas; run from systems/)."""
import pandas as pd

d = pd.read_csv("timing/clean_timing.csv")
d = d[d.timestamp == d.groupby("system").timestamp.transform("max")]          # the latest run per system
pd.set_option("display.width", 200)
for sysname, g in d.groupby("system"):
    g = g.dropna(axis=1, how="all")
    print(f"\n=== {sysname} (threads {g.threads.iloc[0]}, {g.cpu.iloc[0]}, {g.timestamp.max()})")
    s = g.groupby("case").agg(n=("wall_s", "size"), wall_s=("wall_s", "mean"), wall_sd=("wall_s", "std"),
                              per_step=("per_unit_step_s", "mean"), per_step_sd=("per_unit_step_s", "std"),
                              unit=("unit", "first"), peak_gb=("peak_gb", "max"),
                              **({"est_short_h": ("est_full_short_h", "mean"), "est_long_h": ("est_full_long_h", "mean")}
                                 if "est_full_short_h" in g else {}))
    print(s.to_string())
    ps = s.per_step
    if {"alg3_fixed", "alg3_trace"} <= set(ps.index):
        print(f"adaptive (trace) overhead: {ps['alg3_trace'] / ps['alg3_fixed']:.2f}x the fixed-interval cost per step")
    for c in [c for c in ps.index if c.startswith("mc_N")]:
        if "alg3_fixed" in ps.index:
            print(f"Algorithm 3 per particle-step / MC per sample-step ({c}): {ps['alg3_fixed'] / ps[c]:.0f}x")
