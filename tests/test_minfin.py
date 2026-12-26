"""Режим бюджетного правила: каузальность и разбор снимка (строка Ш14 плана)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fxmoment import minfin


@pytest.fixture
def ann() -> pd.DataFrame:
    return minfin.load_announcements()


def test_snapshot_is_well_formed(ann: pd.DataFrame) -> None:
    assert len(ann) > 90
    assert ann["announce_date"].is_monotonic_increasing
    assert ann["announce_date"].notna().all()
    assert set(ann["direction"]) <= set(minfin.REGIMES)
    assert (ann["source_url"].str.startswith("https://")).all()
    named = ann[ann["direction"] != "none"]
    assert named["rub_per_day_bln"].notna().all()
    assert (named["rub_per_day_bln"] > 0).all()
    assert (named["from_date"] <= named["to_date"]).all()
    # период всегда начинается не раньше объявления: иначе признак смотрел бы назад в собственную дату
    assert (named["from_date"] >= named["announce_date"]).all()


def test_regime_uses_only_announcements_published_by_t(ann: pd.DataFrame) -> None:
    """Признак на дату T не меняется, если из снимка убрать всё, что вышло после T."""
    idx = pd.date_range("2021-01-01", "2026-06-30", freq="B")
    full = minfin.regime_series(idx, ann)
    for t in ("2021-03-15", "2022-02-10", "2023-01-20", "2026-03-10", "2026-05-20"):
        cut = pd.Timestamp(t)
        as_of = minfin.regime_series(idx[idx <= cut], ann, as_of=cut)
        assert (as_of == full.loc[as_of.index]).all(), t


def test_regime_marks_the_2022_pause(ann: pd.DataFrame) -> None:
    idx = pd.date_range("2021-12-01", "2023-02-28", freq="B")
    reg = minfin.regime_series(idx, ann)
    assert reg[pd.Timestamp("2021-12-20")] == "buy"
    assert reg[pd.Timestamp("2022-01-25")] == "none"  # ЦБ прекратил покупки 24.01.2022
    assert (reg.loc["2022-06-01":"2022-12-31"] == "none").all()
    assert reg[pd.Timestamp("2023-02-01")] == "sell"


def test_regime_marks_the_2026_pause(ann: pd.DataFrame) -> None:
    idx = pd.date_range("2026-02-01", "2026-06-30", freq="B")
    reg = minfin.regime_series(idx, ann)
    assert (reg.loc["2026-03-10":"2026-04-30"] == "none").all()
    assert reg[pd.Timestamp("2026-06-01")] == "buy"


def test_unknown_direction_is_rejected(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(
        "announce_date,from_date,to_date,direction,rub_per_day_bln,source_url,verified,note\n"
        "2024-01-10,2024-01-15,2024-02-06,hold,1.0,https://example.org,yes,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="неизвестное направление"):
        minfin.load_announcements(path)


def test_diff_rows_use_hit_excess_diff_columns_not_lift_ci(panel, ann: pd.DataFrame) -> None:
    """На строках разниц `sell−buy` и `none−buy` интервал разности `(hit − base)` обязан лежать
    в своих столбцах `hit_excess_diff*`, а не в `lift_ci_*` (где `lift_mean` равен NaN)."""
    idx = pd.bdate_range("2021-01-04", "2024-12-31")
    rng = np.random.default_rng(1)
    rate = pd.Series(10.0 * np.exp(np.cumsum(rng.normal(0, 0.005, len(idx)))), index=idx)
    p = pd.DataFrame({"TJS": rate}, index=idx)
    # события каждые 5 дней — хватает во всех трёх режимах buy/sell/none
    sig = pd.DataFrame({"date": idx[::5], "corridor": "TJS", "indicator": "level", "scenario": "BUY_NOW"})
    tbl = minfin.regime_table(p, sig, None, (idx[0], idx[-1]), corridors=("TJS",), ann=ann)
    assert {"hit_excess_diff", "hit_excess_diff_ci_lo", "hit_excess_diff_ci_hi"} <= set(tbl.columns)
    diffs = tbl[tbl["regime"].str.contains("−")]
    assert len(diffs) >= 2
    assert diffs["hit_mean"].isna().all()
    assert diffs["lift_mean"].isna().all()
    assert diffs["lift_ci_lo"].isna().all() and diffs["lift_ci_hi"].isna().all()
    assert diffs["hit_excess_diff"].notna().all()
    assert diffs["hit_excess_diff_ci_lo"].notna().all() and diffs["hit_excess_diff_ci_hi"].notna().all()
    assert (diffs["hit_excess_diff_ci_lo"] <= diffs["hit_excess_diff"]).all()
    assert (diffs["hit_excess_diff"] <= diffs["hit_excess_diff_ci_hi"]).all()
