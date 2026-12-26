"""Находится ли на случайных рядах устойчивый lift: правила — ADR-0015.

    uv run python experiments/null-calibration/stable.py <каталог с частями>

Входы — вывод `fxm null --parts` по всем вариантам: настоящий ряд (`real.csv.gz`,
`real-parts.csv.gz`) и случайные истории (`part-*.csv.gz`, `part-*-parts.csv.gz`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from search import FIXED, KINDS, MIN_EVENTS, RESULTS, candidates, load

SEEDS = range(10_000, 10_500)  # по каждому виду
LIFT = 1.3
CORRIDORS_NEEDED = 3
WINDOWS_NEEDED = 6
THRESHOLD = 0.10
NAMED = (FIXED, "best_gate0.15_pol_cd2cap3")
KEY = ["kind", "seed", "rule"]
FLAGS = ["beautiful", "with_corridors", "with_windows", "stable"]


def score(rows: pd.DataFrame, parts: pd.DataFrame) -> pd.DataFrame:
    """По строке на вариант в истории: общий lift, сколько валют и полугодий прошли порог."""
    if rows.duplicated(KEY).any() or parts.duplicated([*KEY, "slice", "key"]).any():
        raise SystemExit("строки повторяются между частями")
    weighted = parts.assign(num=parts["hit"] * parts["events"], den=parts["base"] * parts["events"])
    sliced = weighted.groupby([*KEY, "slice"])[["events", "num", "den"]].sum()
    whole = rows.set_index(KEY)[["events", "lift"]]
    for name in ("corridor", "window"):
        got = sliced.xs(name, level="slice").reindex(whole.index)
        same = np.isclose(got["num"] / got["den"], whole["lift"], rtol=0, atol=1e-9, equal_nan=True)
        if not ((got["events"] == whole["events"]).all() and same.all()):
            raise SystemExit(f"части {name} не складываются в объединённые числа")
    passed = (weighted["events"] > 0) & (weighted["hit"] / weighted["base"] >= LIFT)
    counts = weighted.assign(passed=passed).groupby([*KEY, "slice"])["passed"].agg(["sum", "size"])
    for name, expected in (("corridor", 5), ("window", 11)):
        if (counts.xs(name, level="slice")["size"] != expected).any():
            raise SystemExit(f"частей {name} должно быть {expected}")
    out = whole.assign(
        corridors_ok=counts.xs("corridor", level="slice")["sum"],
        windows_ok=counts.xs("window", level="slice")["sum"],
    )
    beautiful = (out["events"] >= MIN_EVENTS) & (out["lift"] >= LIFT)
    corridors = out["corridors_ok"] >= CORRIDORS_NEEDED
    windows = out["windows_ok"] >= WINDOWS_NEEDED
    return out.assign(
        beautiful=beautiful,
        with_corridors=beautiful & corridors,
        with_windows=beautiful & windows,
        stable=beautiful & corridors & windows,
    ).reset_index()


def read(folder: Path, pattern: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(folder.glob(f"{pattern}.csv.gz"))
    files = [f for f in files if not f.name.endswith("-parts.csv.gz")]
    if not files:
        raise SystemExit(f"нет файлов {pattern}.csv.gz в {folder}")
    rows = pd.concat([load(f) for f in files], ignore_index=True)
    parts = pd.concat(
        [load(f.with_name(f.name.replace(".csv.gz", "-parts.csv.gz"))) for f in files],
        ignore_index=True,
    )
    return rows, parts


def main() -> None:
    folder = Path(sys.argv[1])
    real_rows, real_parts = read(folder, "real")
    names = candidates(real_rows)
    real = score(real_rows, real_parts).set_index("rule")
    null = score(*read(folder, "part-*"))

    got = null[null["rule"].isin(names)].groupby(["kind", "seed"]).size()
    plan = pd.MultiIndex.from_product([sorted(KINDS), SEEDS])
    if set(got.index) != set(plan) or (got != len(names)).any():
        raise SystemExit(f"набор неполон: историй {len(got)} из {len(plan)}")

    histories = null[null["rule"].isin(names)].groupby(["kind", "seed"])[FLAGS].sum()
    rows = []
    for kind in KINDS:
        share = (histories.loc[kind] > 0).mean()
        rows.append(
            {"subject": "случайные ряды", "kind": kind, "histories": len(histories.loc[kind])}
            | {f"share_{flag}": share[flag] for flag in FLAGS}
            | {"passes": share["stable"] <= THRESHOLD}
        )
    mine = real.loc[names]
    rows.append(
        {"subject": f"настоящий ряд: вариантов из {len(names)}", "kind": "real", "histories": 1}
        | {f"variants_{flag}": int(mine[flag].sum()) for flag in FLAGS}
    )
    for name in NAMED:
        row = real.loc[name]
        rows.append(
            {"subject": name, "kind": "real", "histories": 1}
            | {k: row[k] for k in ("events", "lift", "corridors_ok", "windows_ok")}
        )

    summary = pd.DataFrame(rows)
    histories.reset_index().to_csv(RESULTS / "stable_histories.csv", index=False)
    summary.to_csv(RESULTS / "stable_summary.csv", index=False)
    print(summary.T.to_string())
    verdict = "защищает" if summary["passes"].dropna().all() else "не защищает"
    print(f"требование устойчивости от случайной находки {verdict}")


if __name__ == "__main__":
    main()
