"""Проверка правил на окнах, которых не было в переборе (ADR-0013).

    uv run python experiments/forward-check/run.py control   # прежние 11 окон на прежнем снимке
    uv run python experiments/forward-check/run.py forward   # 2015-H2…2020-H2 и 2026-H2

`control` обязан дать опубликованные числа, иначе `forward` не запускать."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fxmoment import baselines, metrics
from fxmoment.backtest import run_backtest
from fxmoment.combine.evaluate import evaluate_stream
from fxmoment.config import CORRIDORS
from fxmoment.data.calendar import to_publication_panel
from fxmoment.data.store import RAW_CSV

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "logreg-v1"))
H, TOL = 20, 25.0
STAND = [
    {
        "name": "stand:FINAL",
        "model": "logreg",
        "extra": ["vol", "tech", "usd", "basket", "cal"],
        "gate_rank120": 0.3,
        "target_fpw": 2.0,
    },
    {"name": "stand:level0.35", "model": "level_only", "target_fpw": 0.35},
]
# правило: (событий с закрытым горизонтом, lift, выгода сверх случайного дня) на 2021-H1…2026-H1
PUBLISHED = {
    "calendar:day25": (330, 1.116, 70.6),
    "stream": (645, 1.041, 34.3),
    "stand:FINAL": (570, 1.274, 82.2),
    "stand:level0.35": (492, 1.238, 71.3),
}
SNAPSHOT_END = pd.Timestamp("2026-09-03")  # последний курс, известный авторам кода
EXCLUDED = {("KZT", "2015-H2"), ("UZS", "2017-H2")}  # смена режима курса внутри полугодия

Window = tuple[str, pd.Timestamp, pd.Timestamp]


def halves(first: str, last: str) -> list[Window]:
    out = []
    for p in pd.period_range(first, last, freq="Q")[::2]:
        start = p.start_time
        end = (p + 1).end_time.floor("s")
        out.append((f"{start.year}-H{1 if start.month == 1 else 2}", start, end))
    return out


def load(path: Path) -> pd.DataFrame:
    return to_publication_panel(pd.read_csv(path, parse_dates=["eff_date"]))


def calendar(panel: pd.DataFrame, lo: int, hi: int) -> dict[str, pd.Series]:
    return {c: baselines.calendar_events(panel[c].dropna().index, lo, hi, "first") for c in CORRIDORS}


def as_events(panel: pd.DataFrame, df: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    for c in CORRIDORS:
        e = pd.Series(False, index=panel[c].dropna().index)
        e.loc[pd.DatetimeIndex(df.loc[df["corridor"] == c, "date"])] = True
        out[c] = e
    return out


def stand_events(panel: pd.DataFrame, spec: dict) -> dict[str, pd.Series]:
    import harness

    harness.panel, harness.idx = panel, panel.index
    harness.splits = harness.make_splits(panel.index)
    got: dict[str, pd.Series] = {}
    orig, order = harness.evaluate_events, iter(CORRIDORS * len(harness.splits))

    def spy(rate, events, *a, **k):
        c = next(order)  # стенд обходит коридоры в порядке CORRIDORS внутри каждого окна
        got[c] = events if c not in got else got[c] | events
        return orig(rate, events, *a, **k)

    harness.evaluate_events = spy
    try:
        harness.run(spec)
    finally:
        harness.evaluate_events = orig
    return got


def score(panel: pd.DataFrame, rule: str, events: dict[str, pd.Series], windows: list[Window]) -> list[dict]:
    rows = []
    for c in CORRIDORS:
        rate = panel[c].dropna()
        for name, start, end in windows:
            m = metrics.evaluate_events(rate, events[c], "BUY_NOW", H, (start, end), TOL, with_ci=False)
            rows.append(
                {
                    "rule": rule,
                    "corridor": c,
                    "window": name,
                    **{
                        k: m[k]
                        for k in (
                            "n_events",
                            "n_scored",
                            "hit_mean",
                            "base_mean",
                            "lift_mean",
                            "benefit_fwd_bps",
                            "benefit_random_day_bps",
                            "benefit_excess_bps",
                            "freq_per_week",
                            "empty_month_share",
                        )
                    },
                }
            )
    return rows


def pooled(d: pd.DataFrame) -> dict:
    s = d[d["n_scored"] > 0]
    w = s["n_scored"]
    return {
        "events": int(d["n_events"].sum()),
        "scored": int(w.sum()),
        "lift": (s["hit_mean"] * w).sum() / (s["base_mean"] * w).sum(),
        "excess_bps": (s["benefit_excess_bps"] * w).sum() / w.sum(),
        "freq_per_week": d["freq_per_week"].mean(),
        "empty_month_share": d["empty_month_share"].mean(),
    }


def interval(d: pd.DataFrame, n: int = 10_000) -> tuple[float, float]:
    """95 %: полугодия берутся с возвращением целиком, со всеми коридорами."""
    s = d[d["n_scored"] > 0]
    g = (s["benefit_excess_bps"] * s["n_scored"]).groupby(s["window"]).sum()
    w = s.groupby("window")["n_scored"].sum().reindex(g.index)
    pick = np.random.default_rng(0).integers(0, len(g), (n, len(g)))
    draws = g.to_numpy()[pick].sum(1) / w.to_numpy()[pick].sum(1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def signal_rules(panel: pd.DataFrame) -> dict[str, dict[str, pd.Series]]:
    res = run_backtest(panel, horizons=(H,), tolerances=(TOL,))
    decided = evaluate_stream(res, panel, horizons=(H,), tolerances=(TOL,))[0]
    sent = decided[(decided["decision"] == "sent") & (decided["push_scenario"] == "BUY_NOW")]
    sig = res.signals
    rules = {"stream": as_events(panel, sent)}
    for name in ("level", "ml_localmin"):
        rules[name] = as_events(panel, sig[sig["indicator"] == name])
    for spec in STAND:
        rules[spec["name"]] = stand_events(panel, spec)
    return rules


def table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for (rule, part), d in df.groupby(["rule", "part"], sort=False):
        lo, hi = interval(d) if d["window"].nunique() > 1 else (np.nan, np.nan)
        out.append({"rule": rule, "part": part, **pooled(d), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(out)


def tag(rows: list[dict], part: str) -> list[dict]:
    return [{"part": part, **r} for r in rows]


def control() -> int:
    panel = load(RAW_CSV)
    windows = halves("2021Q1", "2026Q2")
    rules = {"calendar:day25": calendar(panel, 25, 31), **signal_rules(panel)}
    rows = [r for name, ev in rules.items() for r in tag(score(panel, name, ev, windows), "2021-H1…2026-H1")]
    res = table(rows).set_index("rule")
    print(res.round(4).to_string())
    bad = [
        r
        for r, (n, lift, ex) in PUBLISHED.items()
        if (int(res.loc[r, "scored"]), round(res.loc[r, "lift"], 3), round(res.loc[r, "excess_bps"], 1))
        != (n, lift, ex)
    ]
    print("контроль:", "совпало" if not bad else f"НЕ совпало: {bad}")
    return 2 if bad else 0


def forward() -> int:
    panel = load(HERE / "cbr_daily.csv")
    cal = {"calendar:day25": calendar(panel, 25, 31), "calendar:day20-25": calendar(panel, 20, 25)}
    old = halves("2015Q3", "2020Q4")
    end = pd.Timestamp("2026-12-31 23:59:59")
    new = [("2026-H2", pd.Timestamp("2026-07-01"), end)]
    seen = [("2026-H2", pd.Timestamp("2026-07-01"), SNAPSHOT_END + pd.Timedelta(hours=23))]
    unseen = [("2026-H2", SNAPSHOT_END + pd.Timedelta(days=1), end)]
    rows = []
    for name, ev in cal.items():
        got = score(panel, name, ev, old)
        rows += tag(got, "2015-H2…2020-H2")
        rows += tag([r for r in got if (r["corridor"], r["window"]) not in EXCLUDED], "без двух девальваций")
    for name, ev in {**cal, **signal_rules(panel)}.items():
        rows += tag(score(panel, name, ev, new), "2026-H2")
        rows += tag(score(panel, name, ev, seen), "01.07–03.09.2026")
        rows += tag(score(panel, name, ev, unseen), "с 04.09.2026")
    res = table(rows)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "cells.csv", index=False)
    res.to_csv(out / "summary.csv", index=False)
    print(res.round(4).to_string())
    print("последний день публикации:", panel.index[-1].date())
    return 0


if __name__ == "__main__":
    sys.exit({"control": control, "forward": forward}[sys.argv[1]]())
