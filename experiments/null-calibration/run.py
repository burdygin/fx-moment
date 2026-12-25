"""Те же правила тем же кодом на рядах без закономерности (ADR-0014).

    uv run python experiments/null-calibration/run.py <историй каждого вида> <процессов> <выход.csv> [первое число]

Строка kind=real — настоящий ряд, контроль опубликованных чисел."""
from __future__ import annotations

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "logreg-v1"))
import harness  # noqa: E402

from fxmoment import baselines, metrics  # noqa: E402
from fxmoment.backtest import run_backtest  # noqa: E402
from fxmoment.combine.evaluate import evaluate_stream  # noqa: E402

# интервалы внутри одной истории не нужны: разброс даёт сам набор историй; на точечные числа не влияют
metrics.bootstrap_ci = metrics.block_bootstrap_ci = lambda *a, **k: (float("nan"), float("nan"))

FULL = harness.load_panel()
# последний тестовый день — 30.06.2026; ещё 20 дней публикации только закрывают горизонт
LAST = FULL.index.searchsorted(pd.Timestamp("2026-06-30"), side="right") + 20
REAL = FULL.iloc[:LAST]
BLOCK = 20
STAND = [
    {"name": "stand:FINAL", "model": "logreg", "extra": ["vol", "tech", "usd", "basket", "cal"],
     "gate_rank120": 0.3, "target_fpw": 2.0},
    {"name": "stand:level0.35", "model": "level_only", "target_fpw": 0.35},
    {"name": "stand:level1.0", "model": "level_only", "target_fpw": 1.0},
]


def synthetic(kind: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng([seed, {"day": 1, "block": 2}[kind]])
    steps = np.log(REAL).diff().loc["2018-01-01":].dropna().to_numpy()
    n = len(REAL) - 1
    size = 1 if kind == "day" else BLOCK
    m = n // size + 1
    start = rng.integers(0, len(steps) - size + 1, m)
    pick = (start[:, None] + np.arange(size)).ravel()[:n]
    sign = np.repeat(rng.choice([-1.0, 1.0], m), size)[:n]
    path = np.vstack([np.log(REAL.iloc[0].to_numpy()), steps[pick] * sign[:, None]]).cumsum(0)
    return pd.DataFrame(np.exp(path), index=REAL.index, columns=REAL.columns)


def pooled(d: pd.DataFrame) -> dict:
    d = d[d["n_scored"] > 0]
    w = d["n_scored"]
    return {
        "events": int(w.sum()),
        "hit": (d["hit_mean"] * w).sum() / w.sum(),
        "base": (d["base_mean"] * w).sum() / w.sum(),
        "lift": (d["hit_mean"] * w).sum() / (d["base_mean"] * w).sum(),
        "excess_bps": (d["benefit_excess_bps"] * w).sum() / w.sum(),
        "fwd_bps": (d["benefit_fwd_bps"] * w).sum() / w.sum(),
    }


def history(kind: str, seed: int) -> list[dict]:
    panel = REAL if kind == "real" else synthetic(kind, seed)
    out = []
    res = run_backtest(panel, horizons=(20,), tolerances=(25.0,))
    for name, g in res.matrix.groupby("indicator"):
        out.append({"rule": name, **pooled(g)})
    stream = evaluate_stream(res, panel, horizons=(20,), tolerances=(25.0,))[1]
    out.append({"rule": "stream", **pooled(stream[stream["scenario"] == "BUY_NOW"])})
    cal = baselines.calendar_matrix(panel, res.splits)
    for name, g in cal[cal["mode"] == "first"].groupby("rule"):
        out.append({"rule": f"calendar:{name}", **pooled(g)})
    harness.panel, harness.idx = panel, panel.index
    harness.splits = harness.make_splits(panel.index)
    orig = harness.evaluate_events
    for spec in STAND:
        rows: list[dict] = []

        def spy(*a, _rows=rows, **k):
            _rows.append(orig(*a, **k))
            return _rows[-1]

        harness.evaluate_events = spy
        try:
            harness.run(spec)
        finally:
            harness.evaluate_events = orig
        out.append({"rule": spec["name"], **pooled(pd.DataFrame(rows))})
    return [{"kind": kind, "seed": seed, **r} for r in out]


def main() -> None:
    n, jobs, path = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 0  # части одного расчёта на разных машинах
    todo = [("real", 0)] + [(k, s) for s in range(first, first + n) for k in ("day", "block")]
    done: list[dict] = []
    with ProcessPoolExecutor(jobs) as pool:
        futs = {pool.submit(history, *t): t for t in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                done += f.result()
            except Exception as e:  # упавшая история видна в выводе и в числе строк
                print("ОШИБКА", futs[f], repr(e), flush=True)
                continue
            if i % 10 == 0 or i == len(todo) or futs[f][0] == "real":
                pd.DataFrame(done).to_csv(path, index=False)
                print(f"{i}/{len(todo)}", flush=True)
            if futs[f][0] == "real":
                print(pd.DataFrame(f.result()).to_string(), flush=True)


if __name__ == "__main__":
    main()
