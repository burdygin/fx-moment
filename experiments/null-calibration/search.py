"""Сколько даёт сам перебор вариантов стенда: второй шаг ADR-0014.

    uv run python experiments/null-calibration/search.py <real.csv> <part-*.csv …>

Входы — вывод `fxm null` со всеми переносимыми вариантами: настоящий ряд и случайные истории.
На каждой истории берётся вариант с наибольшим lift среди тех, что дали не меньше 300 сигналов."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).with_name("results")
KINDS = ("day", "block")
HISTORIES = 1000  # по каждому виду
MIN_EVENTS = 300
FIXED = "FINAL_lr_exAll_gate0.3_fpw2"


def load(path: str) -> pd.DataFrame:
    """Строки стенда из вывода fxm null; имя варианта — без приставки «stand:»."""
    df = pd.read_csv(path)
    df = df[df["rule"].str.startswith("stand:")]
    return df.assign(rule=df["rule"].str.removeprefix("stand:"))


def candidates(real: pd.DataFrame) -> list[str]:
    """Опубликованные варианты первой волны, которые умеет fxm null, без календаря."""
    published = set(pd.read_csv(ROOT / "experiments/logreg-v1/results/all_results.csv")["name"])
    found = sorted(n for n in published & set(real["rule"]) if "calendar" not in n)
    if len(found) != 76:
        raise SystemExit(f"вариантов {len(found)}, а в ADR-0014 их 76")
    return found


def best(df: pd.DataFrame) -> pd.DataFrame:
    """Вариант с наибольшим lift в каждой истории; при равенстве — первый по имени."""
    enough = df[df["events"] >= MIN_EVENTS].sort_values("rule", kind="stable")
    top = enough.groupby(["kind", "seed"])["lift"].idxmax()
    return enough.loc[top].set_index(["kind", "seed"]).sort_index()


def main() -> None:
    real = load(sys.argv[1])
    names = candidates(real)
    null = pd.concat([load(p) for p in sys.argv[2:]], ignore_index=True)
    if null.duplicated(["kind", "seed", "rule"]).any():
        raise SystemExit("истории повторяются между частями")
    got = null[null["rule"].isin([*names, FIXED])].groupby(["kind", "seed"]).size()
    plan = pd.MultiIndex.from_product([sorted(KINDS), range(HISTORIES)])
    if set(got.index) != set(plan) or (got != len(names) + 1).any():
        raise SystemExit(f"набор неполон: историй {len(got)} из {len(plan)}")
    grid = null[null["rule"].isin(names)]
    if not np.isfinite(grid.loc[grid["events"] >= MIN_EVENTS, ["lift", "excess_bps"]].to_numpy()).all():
        raise SystemExit("в расчёте есть пропуски или бесконечности")
    if (left := (grid["events"] >= MIN_EVENTS).groupby([grid["kind"], grid["seed"]]).sum().min()) < 1:
        raise SystemExit(f"есть история без вариантов на {MIN_EVENTS} сигналов: {left}")

    top = best(grid)
    chosen = best(real[real["rule"].isin(names)]).iloc[0]
    fixed = null[null["rule"] == FIXED].set_index(["kind", "seed"]).sort_index()
    print(f"настоящий ряд: {chosen['rule']}, lift {chosen['lift']:.3f}, {chosen['excess_bps']:+.1f} бп")
    rows = []
    for kind in KINDS:
        t, f = top.loc[kind], fixed.loc[kind]
        for column in ("lift", "excess_bps"):
            rows.append(
                {
                    "kind": kind,
                    "measure": column,
                    "histories": len(t),
                    "real_best": chosen[column],
                    "null_best_mean": t[column].mean(),
                    "null_best_p95": np.percentile(t[column], 95),
                    "share_ge_real": float((t[column] >= chosen[column]).mean()),
                    "null_fixed_mean": f[column].mean(),
                    "search_adds": t[column].mean() - f[column].mean(),
                }
            )
    out = pd.DataFrame(rows)
    out["passes"] = out["real_best"] > out["null_best_p95"]
    top.reset_index().to_csv(RESULTS / "search_best.csv", index=False)
    out.to_csv(RESULTS / "search_summary.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(
        "по порогу (lift, оба вида):",
        "отличим" if out[out["measure"] == "lift"]["passes"].all() else "не отличим",
    )


if __name__ == "__main__":
    main()
