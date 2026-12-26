import numpy as np
import pandas as pd
import pytest

from fxmoment import regret
from fxmoment.backtest.walkforward import Split
from fxmoment.config import BUY_NOW, WINDOW_CLOSING


def test_rest_of_month_hit_reads_the_calendar():
    idx = pd.bdate_range("2024-01-01", "2024-02-29")
    rising = pd.Series(np.linspace(100, 110, len(idx)), index=idx)
    hit = regret.rest_of_month_hit(rising)
    assert np.isnan(hit.loc["2024-01-31"]) and np.isnan(hit.iloc[-1])  # последний день месяца
    assert hit.drop(["2024-01-31", "2024-02-29"]).eq(1.0).all()  # растущий ряд: сегодня всегда не хуже
    falling = regret.rest_of_month_hit(rising[::-1].set_axis(idx))
    assert falling.drop(["2024-01-31", "2024-02-29"]).eq(0.0).all()


def test_reversal_regret_pairs_last_buy_now_within_k():
    idx = pd.bdate_range("2024-01-01", "2024-06-28")
    rate = pd.Series(np.linspace(100, 110, len(idx)), index=idx)
    panel = pd.DataFrame({"TJS": rate})
    splits = [Split(0, idx[0], idx[0], idx[-1])]
    t0, t0b, t1, far = idx[8], idx[10], idx[15], idx[60]
    signals = pd.DataFrame(
        {
            "date": [t0, t0b, t1, far],
            "corridor": "TJS",
            "indicator": ["level", "level", "reversal", "reversal"],
            "scenario": [BUY_NOW, BUY_NOW, WINDOW_CLOSING, WINDOW_CLOSING],
            "split": 0,
        }
    )
    table = regret.reversal_regret_table(signals, None, panel, splits, k=20, h=5)
    assert list(table.columns) == regret.COLUMNS
    assert set(table["pairing"]) == {"events"}  # потока нет — строк stream нет
    row = table[table["corridor"] == "TJS"].iloc[0]
    assert row["n_reversal"] == 2 and row["n_paired"] == 1  # второй разворот дальше k дней
    assert row["days_since_buy_median"] == 5  # последний BUY_NOW, а не первый
    assert row["regret_median_bps"] == pytest.approx((rate[t1] / rate[t0b] - 1) * 1e4)
    assert row["share_regret_positive"] == 1.0
    # растущий ряд: разворот «подтверждается» всегда, но и база равна единице → lift 1
    assert row["hit_fwd"] == pytest.approx(1.0) and row["lift_fwd"] == pytest.approx(1.0)
    assert row["lift_rest_of_month"] == pytest.approx(1.0)
    all_row = table[table["corridor"] == "all"].iloc[0]
    assert all_row["n_reversal"] == 2


def test_reversal_regret_uses_half_year_and_month_block_bootstrap():
    """Пять одинаковых коридоров — одно наблюдение в каждом полугодии и месяце: блочный интервал
    строки `all` обязан совпадать с интервалом одного коридора, а не сужаться как i.i.d."""
    idx = pd.bdate_range("2021-01-01", "2023-12-29")
    # 6 полугодий с разными направлениями движения курса внутри каждого полугодия
    splits = []
    values = np.full(len(idx), 100.0)
    sig_rows = []
    for sid, (a, b, step) in enumerate(
        [
            ("2021-01-01", "2021-06-30", 0.3),
            ("2021-07-01", "2021-12-31", -0.2),
            ("2022-01-01", "2022-06-30", 0.6),
            ("2022-07-01", "2022-12-31", -0.1),
            ("2023-01-01", "2023-06-30", 0.4),
            ("2023-07-01", "2023-12-29", 0.1),
        ]
    ):
        mask = (idx >= a) & (idx <= b)
        pos = np.flatnonzero(mask)
        splits.append(
            Split(
                sid, idx[0], pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(hours=23, minutes=59, seconds=59)
            )
        )
        values[pos] = 100.0 + step * np.arange(len(pos))
        # по 2 пары BUY_NOW -> WINDOW_CLOSING в разных месяцах каждого полугодия
        for off in (5, 45):
            for c in ("AMD", "KGS", "KZT", "TJS", "UZS"):
                sig_rows.append(
                    {
                        "date": idx[pos[off]],
                        "corridor": c,
                        "indicator": "level",
                        "scenario": BUY_NOW,
                        "split": sid,
                    }
                )
                sig_rows.append(
                    {
                        "date": idx[pos[off + 4]],
                        "corridor": c,
                        "indicator": "reversal",
                        "scenario": WINDOW_CLOSING,
                        "split": sid,
                    }
                )
    rate = pd.Series(values, index=idx)
    panel = pd.DataFrame({c: rate for c in ("AMD", "KGS", "KZT", "TJS", "UZS")}, index=idx)
    table = regret.reversal_regret_table(pd.DataFrame(sig_rows), None, panel, splits, k=20, h=5)
    assert {"regret_ci_lo_by_month", "regret_ci_hi_by_month"} <= set(table.columns)
    one = table[table["corridor"] == "TJS"].iloc[0]
    pooled = table[table["corridor"] == "all"].iloc[0]
    assert pooled["regret_ci_lo"] == pytest.approx(one["regret_ci_lo"])
    assert pooled["regret_ci_hi"] == pytest.approx(one["regret_ci_hi"])
    assert pooled["regret_ci_lo_by_month"] == pytest.approx(one["regret_ci_lo_by_month"])
    assert pooled["regret_ci_hi_by_month"] == pytest.approx(one["regret_ci_hi_by_month"])
