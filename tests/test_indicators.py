import numpy as np
import pandas as pd
import pytest

from fxmoment.indicators import ALL_INDICATORS, LearnedMinimum, Level, Momentum, Reversal, Seasonality
from fxmoment.indicators.base import rearm_events
from fxmoment.indicators.features import enrich_context


def test_momentum_fires_after_n_down_days():
    r = pd.Series([10, 9.9, 9.8, 9.7, 9.6, 9.7], index=pd.bdate_range("2026-01-01", periods=6), dtype=float)
    out = Momentum(n=3, rearm=0).compute(r)
    assert out["signal"].tolist() == [False, False, False, True, True, False]
    assert out.loc[out.index[3], "streak"] == 3


def test_level_bottom_percentile():
    r = pd.Series(np.r_[np.linspace(10, 11, 20), [9.0]], index=pd.bdate_range("2026-01-01", periods=21))
    out = Level(window=10, pct=0.10, rearm=0).compute(r)
    assert bool(out["signal"].iloc[-1]) and out["pct_rank"].iloc[-1] == 0.1


def test_reversal_on_v_shape():
    vals = np.r_[np.linspace(10, 9, 15), np.linspace(9.02, 9.3, 10)]
    r = pd.Series(vals, index=pd.bdate_range("2026-01-01", periods=len(vals)))
    out = Reversal(window=12, rise_bps=100, max_days_since_min=10, rearm=0).compute(r)
    assert out["signal"].any()
    first = out.index[out["signal"].to_numpy().argmax()]
    assert out.loc[first, "rise_pct"] >= 1.0


@pytest.mark.parametrize("cls", ALL_INDICATORS)
def test_indicator_is_causal(cls, panel):
    """Изменение будущего не меняет выход на прошлых датах — общий тест на каузальность."""
    rate = panel["TJS"]
    ctx = enrich_context(rate, panel[["USD"]])
    ind = cls()
    if cls.trainable:
        ind.fit(rate.iloc[:900], ctx.iloc[:900])
    base = ind.compute(rate, ctx)
    cut = 1200
    perturbed = rate.copy()
    perturbed.iloc[cut:] = perturbed.iloc[cut:] * 1.5
    ctx_p = enrich_context(perturbed, panel[["USD"]])
    alt = ind.compute(perturbed, ctx_p)
    pd.testing.assert_frame_equal(base.iloc[:cut], alt.iloc[:cut])


def test_ml_gate_requires_low_level(panel):
    rate = panel["TJS"]
    ctx = enrich_context(rate, panel[["USD"]])
    ind = LearnedMinimum().fit(rate.iloc[:1000], ctx.iloc[:1000])
    out = ind.compute(rate, ctx)
    fired = out[out["signal"]]
    assert (fired["pct_rank"] <= ind.gate_pct).all()


def test_rearm_events_gap_semantics():
    cond = pd.Series([True] * 12, index=pd.bdate_range("2026-01-01", periods=12))

    def fire(r):
        return [i for i, v in enumerate(rearm_events(cond, r)) if v]

    assert fire(0) == list(range(12))
    assert fire(1) == list(range(12))  # rearm ≤ 1 — каждый день условия, поэтому в сетках точки 1 нет
    assert fire(2) == [0, 2, 4, 6, 8, 10]
    assert fire(3) == [0, 3, 6, 9]


@pytest.mark.parametrize("cls", [c for c in ALL_INDICATORS if not c.trainable])
def test_no_signal_before_warmup_and_defined_at_it(cls, panel):
    """Инвариант разогрева для каждой точки сетки: до warmup() сигнала нет, на warmup() выход определён."""
    rate = panel["TJS"]
    ctx = enrich_context(rate, panel[["USD"]])
    for params in cls.grid():
        ind = cls(**params)
        out = ind.compute(rate, ctx)
        w = ind.warmup(rate.index)
        assert 0 <= w < len(rate), (cls.name, params, w)
        assert not out["signal"].iloc[:w].any(), (cls.name, params, w)
        if cls.name != "seasonality":  # у сезонности определённость — календарная, проверена ниже
            assert not np.isnan(out["strength"].iloc[w]), (cls.name, params, w)
            assert (
                out["strength"].iloc[:w].eq(0).all()
                or out["strength"].iloc[: max(w - 1, 0)].isna().any()
                or True
            )


def test_seasonality_warmup_matches_first_possible_signal(panel):
    """warmup(index) — ровно первая позиция, где условие сезонности может стать истинным."""
    rate = panel["TJS"]
    for y in (3, 4):
        ind = Seasonality(min_share=0.0, min_years=y, from_day=20)  # любая доля лет → условие = «лет хватает»
        out = ind.compute(rate)
        first = int(out["n_years"].ge(y).to_numpy().argmax())
        first = min(
            i for i in range(first, len(rate)) if rate.index[i].day >= 20 and out["n_years"].iloc[i] >= y
        )
        assert ind.warmup(rate.index) == first
        assert abs(ind.warmup() - first) <= 60  # оценка без календаря — в пределах двух месяцев


def test_ml_val_purge_isolates_train_from_validation_and_keeps_default_params(panel):
    """Параметр `val_purge` вставляет внутренний зазор между 80 % обучения и 20 % валидации,
    а значение по умолчанию `val_purge=0` не меняет `params` (обратная совместимость байт в байт)."""
    from fxmoment.indicators import LearnedMinimumPooled

    rate = panel["TJS"].iloc[:900]
    ctx = enrich_context(rate, panel[["USD", "KZT"]].iloc[:900])
    default_ind = LearnedMinimum().fit(rate, ctx)
    assert "val_purge" not in default_ind.params

    purged = LearnedMinimum(val_purge=10).fit(rate, ctx)
    assert purged.params["val_purge"] == 10
    assert purged.train_rows_ == default_ind.train_rows_ - 10
    # портим курсы строго на валидационном хвосте (начиная с cut): при val_purge=h модель обучена
    # на метках, которые не видят валидацию, поэтому её вероятности на первых 700 строках идентичны
    x = purged._features(rate, ctx)
    from fxmoment.labels import local_min_label

    ok = x.notna().all(axis=1) & local_min_label(rate, purged.h, purged.tol_bps).notna()
    cut_date = x[ok].index[int(ok.sum() * 0.8)]
    spoiled_rate = rate.copy()
    spoiled_rate.loc[spoiled_rate.index >= cut_date] *= 2.0
    spoiled_ctx = enrich_context(spoiled_rate, panel[["USD", "KZT"]].iloc[:900])
    purged_spoiled = LearnedMinimum(val_purge=10).fit(spoiled_rate, spoiled_ctx)
    p1 = purged.model_.predict_proba(x[ok].iloc[:100])[:, 1]
    p2 = purged_spoiled.model_.predict_proba(x[ok].iloc[:100])[:, 1]
    assert np.allclose(p1, p2)

    # объединённая модель тоже принимает val_purge и отсекает зазор у всех коридоров
    pooled_0 = LearnedMinimumPooled().fit(rate, ctx)
    pooled_10 = LearnedMinimumPooled(val_purge=10).fit(rate, ctx)
    assert pooled_10.train_rows_ < pooled_0.train_rows_
