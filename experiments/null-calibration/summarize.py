"""Место настоящего результата среди случайных историй и порог ADR-0014.

    uv run python experiments/null-calibration/summarize.py [out-*.csv …]

Без аргументов берёт опубликованный набор results/histories.csv. Свод пишет в results/summary.csv.

Правило отличимо от случайности, если его выгода выше 95-го перцентиля в обоих видах рядов.
Свод не строится, пока набор неполон: нужны обе разновидности рядов, числа 0…199 и конечные значения."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).with_name("results")
KINDS = {"day", "block"}
HISTORIES = 200  # по каждому виду, ADR-0014
RULES = {
    *("stream", "level", "ml_localmin", "dip_vs_trend", "momentum", "reversal", "seasonality"),
    *("calendar:day25", "calendar:day20-25", "stand:FINAL", "stand:level0.35", "stand:level1.0"),
}


def main() -> None:
    paths = sys.argv[1:] or [RESULTS / "histories.csv"]
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    real = df[df["kind"] == "real"].groupby("rule")
    if (real[["lift", "excess_bps"]].nunique() > 1).any().any():
        raise SystemExit("контроль: строки real разошлись между частями")
    real = real[["lift", "excess_bps"]].first()
    null = df[df["kind"] != "real"]
    if null.duplicated(["kind", "seed", "rule"]).any():
        raise SystemExit("истории повторяются между частями")
    if not np.isfinite(df[["lift", "excess_bps"]]).all().all():
        raise SystemExit("в расчёте есть пропуски или бесконечности")
    plan = {(k, s) for k in KINDS for s in range(HISTORIES)}
    if found := (set(real.index) | set(null["rule"])) ^ RULES:
        raise SystemExit(f"набор правил не тот, расходятся: {sorted(found)}")
    for rule in sorted(RULES):
        got = set(null.loc[null["rule"] == rule, ["kind", "seed"]].itertuples(index=False, name=None))
        if rule not in real.index or got != plan:
            raise SystemExit(f"{rule}: историй {len(got & plan)} из {len(plan)}, лишних {len(got - plan)}")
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
    out.to_csv(RESULTS / "summary.csv", index=False)
    print(out.round(3).to_string(index=False))
    best = null.pivot(index=["kind", "seed"], columns="rule", values="excess_bps").max(axis=1)
    top = real["excess_bps"].max()
    print(
        f"лучшее из {len(RULES)} правил не ниже {top:.1f} бп:", (best >= top).groupby("kind").mean().to_dict()
    )
    both = out.groupby("rule")["passes"].all()
    print("отличимы от случайности:", ", ".join(both[both].index) or "ни одно")


if __name__ == "__main__":
    main()
