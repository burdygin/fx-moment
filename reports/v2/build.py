"""Пересборка затронутых аудитом таблиц в `reports/v2/` без изменения `reports/latest/`.

Команда запуска из корня репозитория:
    OMP_NUM_THREADS=2 uv run python reports/v2/build.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fxmoment import analysis, client_window, evening, execution, minfin, regret
from fxmoment.backtest.engine import BacktestResult, run_backtest
from fxmoment.backtest.walkforward import make_splits
from fxmoment.config import ANALYSIS_START, CORRIDORS
from fxmoment.data.store import FORTS_CSV, load_forts_raw, load_panel, repo_root
from fxmoment.indicators.ml import LearnedMinimum

OUT = Path(__file__).resolve().parent


class LearnedMinimumPurged10(LearnedMinimum):
    def __init__(self, **kwargs) -> None:
        super().__init__(val_purge=10, **kwargs)


def build_ml_purge_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Находка 8: замер `val_purge=0` (по умолчанию) против `val_purge=10` на 11 полугодиях."""
    res0 = run_backtest(panel, indicators=(LearnedMinimum,), horizons=(20,), tolerances=(25.0,))
    res10 = run_backtest(panel, indicators=(LearnedMinimumPurged10,), horizons=(20,), tolerances=(25.0,))
    s0 = res0.summary(h=20, tol_bps=25.0).set_index("corridor")
    s10 = res10.summary(h=20, tol_bps=25.0).set_index("corridor")
    cmp_ml = analysis.paired_pooled_both(res0.matrix, res10.matrix, h=20, tol_bps=25.0)
    pooled = cmp_ml[cmp_ml["indicator"] == "ml_localmin"].iloc[0]
    rows: list[dict] = []
    for c in CORRIDORS:
        a, b = s0.loc[c], s10.loc[c]
        rows.append(
            {
                "corridor": c,
                "events_purge0": int(a["events"]),
                "events_purge10": int(b["events"]),
                "lift_pooled_purge0": float(a["lift_mean_pooled"]),
                "lift_pooled_purge10": float(b["lift_mean_pooled"]),
                "diff_lift": float(b["lift_mean_pooled"] - a["lift_mean_pooled"]),
                "excess_med_purge0_bps": float(a["benefit_excess_median_bps"]),
                "excess_med_purge10_bps": float(b["benefit_excess_median_bps"]),
                "diff_lift_ci_lo": float("nan"),
                "diff_lift_ci_hi": float("nan"),
                "diff_lift_ci_lo_by_window": float("nan"),
                "diff_lift_ci_hi_by_window": float("nan"),
            }
        )
    rows.append(
        {
            "corridor": "all",
            "events_purge0": int(pooled["events_a"]),
            "events_purge10": int(pooled["events_b"]),
            "lift_pooled_purge0": float(pooled["lift_a"]),
            "lift_pooled_purge10": float(pooled["lift_b"]),
            "diff_lift": float(pooled["diff_lift"]),
            "excess_med_purge0_bps": float(pooled["benefit_a"]),
            "excess_med_purge10_bps": float(pooled["benefit_b"]),
            "diff_lift_ci_lo": float(pooled["diff_lift_ci_lo"]),
            "diff_lift_ci_hi": float(pooled["diff_lift_ci_hi"]),
            "diff_lift_ci_lo_by_window": float(pooled["diff_lift_ci_lo_by_window"]),
            "diff_lift_ci_hi_by_window": float(pooled["diff_lift_ci_hi_by_window"]),
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    root = repo_root()
    latest = root / "reports" / "latest"
    fixed_matrix = pd.read_csv(root / "reports" / "fixed" / "matrix.csv")

    panel = load_panel()
    splits = make_splits(panel.loc[ANALYSIS_START:].index)
    assert splits[-1].test_end <= pd.Timestamp("2026-06-30 23:59:59")
    since, until = splits[0].test_start, splits[-1].test_end

    signals = pd.read_csv(latest / "signals.csv", parse_dates=["date"])
    matrix = pd.read_csv(latest / "matrix.csv")
    calibration = pd.read_csv(latest / "calibration.csv")
    decided = pd.read_csv(latest / "stream_decisions.csv", parse_dates=["date"])
    result = BacktestResult(signals=signals, matrix=matrix, calibration=calibration, splits=splits)

    monthly = analysis.monthly_baseline_table(result, panel)
    monthly.to_csv(OUT / "monthly_baseline.csv", index=False)

    reg = regret.reversal_regret_table(signals, decided, panel, splits)
    reg.to_csv(OUT / "reversal_regret.csv", index=False)

    spreads = execution.load_spreads(panel, since=since, until=until)
    surv = execution.execution_survival_table(signals, decided, panel, spreads)
    surv.to_csv(OUT / "execution_survival.csv", index=False)

    if FORTS_CSV.exists():
        ev = evening.evening_gate_table(decided, panel, load_forts_raw(), since=since, until=until)
        ev.to_csv(OUT / "evening_gate.csv", index=False)

    _, cw_sum = client_window.client_window_tables(panel, splits, decided)
    cw_sum.to_csv(OUT / "client_window.csv", index=False)

    cal_fix = analysis.calibration_vs_fixed(matrix, fixed_matrix)
    cal_fix.to_csv(OUT / "calibration_vs_fixed.csv", index=False)

    mf = minfin.regime_table(panel, signals, decided, (since, until))
    mf.to_csv(OUT / "minfin_regime.csv", index=False)

    ml_purge = build_ml_purge_table(panel)
    ml_purge.to_csv(OUT / "ml_internal_purge.csv", index=False)

    print("Собраны таблицы в reports/v2/:", sorted(p.name for p in OUT.glob("*.csv")))


if __name__ == "__main__":
    main()
