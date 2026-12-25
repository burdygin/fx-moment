"""Место настоящего результата среди случайных историй и порог ADR-0014.

    uv run python experiments/null-calibration/summarize.py <out-*.csv …>

Правило отличимо от случайности, если его выгода выше 95-го перцентиля в обоих видах рядов."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd


def main() -> None:
    df = pd.concat([pd.read_csv(p) for p in sys.argv[1:]], ignore_index=True)
    real = df[df["kind"] == "real"].groupby("rule")
    if (real[["lift", "excess_bps"]].nunique() > 1).any().any():
        raise SystemExit("контроль: строки real разошлись между частями")
    real = real[["lift", "excess_bps"]].first()
    null = df[df["kind"] != "real"]
    if null.duplicated(["kind", "seed", "rule"]).any():
        raise SystemExit("истории повторяются между частями")
    rows = []
    for (rule, kind), d in null.groupby(["rule", "kind"]):
        r = real.loc[rule]
        rows.append(
            {
                "rule": rule,
                "kind": kind,
                "histories": len(d),
                "real_lift": r["lift"],
                "null_lift": d["lift"].mean(),
                "lift_p95": np.nanpercentile(d["lift"], 95),
                "real_bps": r["excess_bps"],
                "null_bps": d["excess_bps"].mean(),
                "bps_p95": np.nanpercentile(d["excess_bps"], 95),
                "share_null_ge_real": float((d["excess_bps"] >= r["excess_bps"]).mean()),
            }
        )
    out = pd.DataFrame(rows)
    out["passes"] = out["real_bps"] > out["bps_p95"]
    print(out.round(3).to_string(index=False))
    both = out.groupby("rule")["passes"].all()
    print("отличимы от случайности:", ", ".join(both[both].index) or "ни одно")


if __name__ == "__main__":
    main()
