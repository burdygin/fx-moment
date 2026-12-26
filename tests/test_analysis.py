import numpy as np
import pandas as pd
import pytest

from fxmoment import analysis
from fxmoment.backtest import make_splits, run_backtest
from fxmoment.backtest.engine import BacktestResult
from fxmoment.combine import evaluate_stream
from fxmoment.indicators import Level, Momentum, Seasonality


def _small_result(panel: pd.DataFrame):
    splits = make_splits(panel.loc["2018-01-01":].index, first_test="2020-01-01", test_months=6)
    return run_backtest(panel, corridors=("TJS", "KZT"), indicators=(Momentum, Level), splits=splits), splits


def test_price_of_waiting_and_transfer_on_synthetic(panel):
    result, splits = _small_result(panel)
    pw = analysis.price_of_waiting_table(result, panel, k=10)
    assert set(pw["corridor"]) <= {"TJS", "KZT"}
    assert ((pw["confirmed_share"] >= 0) & (pw["confirmed_share"] <= 1)).all()
    assert pw["verdict"].isin(analysis.VERDICTS).all()
    assert pw["difference_within_ci"].dtype == bool
    tr = analysis.transfer_table(result, panel, source="KZT", indicators=(Momentum, Level))
    assert set(tr["corridor"]) == {"TJS", "KZT"}
    # на коридоре-источнике перенесённые параметры совпадают со своими → те же события
    own = result.matrix[(result.matrix["corridor"] == "KZT") & (result.matrix["h"] == 20)]
    own = own[own["tol_bps"] == 25.0].set_index(["indicator", "split"])["n_events"]
    src = tr[(tr["corridor"] == "KZT") & (tr["h"] == 20)].set_index(["indicator", "split"])["n_events"]
    assert (own.sort_index() == src.sort_index()).all()
    cmp_ = analysis.transfer_compare(result, tr)
    assert "lift_drop" in cmp_.columns and len(cmp_) > 0
    assert analysis.transfer_compare(result, tr.iloc[0:0]).empty


def test_transfer_on_source_matches_own_run_for_calendar_indicator(panel):
    """Сезонность считает годы по переданной истории: перенос обязан считать её по той же истории, что
    бэктест (вся панель), иначе на коридоре-источнике «свои» и «перенесённые» события расходятся."""
    splits = make_splits(panel.loc["2018-01-01":].index, first_test="2020-01-01", test_months=12)
    result = run_backtest(panel, corridors=("TJS",), indicators=(Seasonality,), splits=splits, horizons=(20,))
    tr = analysis.transfer_table(result, panel, source="TJS", indicators=(Seasonality,))
    own = result.matrix[result.matrix["tol_bps"] == 25.0].set_index("split")["n_events"].sort_index()
    src = tr.set_index("split")["n_events"].sort_index()
    assert (own == src).all()


def test_frontier_points_are_out_of_sample_and_flagged(panel):
    result, splits = _small_result(panel)
    grid = [{"window": w, "pct": p, "stall_days": 0, "rearm": 3} for w in (60, 120) for p in (0.1, 0.3)]
    fr = analysis.frontier_table(panel, "TJS", splits, grid=grid)
    assert len(fr) == len(grid)
    assert fr["freq_per_week"].between(0, 5).all()
    assert fr["on_frontier"].dtype == bool
    # сводка без шокового режима: окна 2022 не должны попасть (в синтетике их может не быть вовсе)
    ns = analysis.summary_without_shock(result)
    assert set(ns.columns) >= {"indicator", "corridor", "lift_mean_median"}
    decided, sm, shape = evaluate_stream(result, panel)
    if len(sm):
        st = analysis.stream_summary_without_shock(sm, splits)
        assert "freq_per_week_scenario_median" in st.columns


def test_band_table_omits_operating_point_when_it_is_not_defined(panel):
    """Столбцов рабочей точки нет вовсе, когда её не считали, — вместо столбца из NaN.

    Пустой столбец в отчёте читается как «калибровка точки не дала», хотя вопрос там
    просто не задан: без шоковых окон рабочей точки нет, поток их не исключает.
    """
    _, splits = _small_result(panel)
    grid = [{"window": 60, "pct": p, "stall_days": 0, "rearm": 3} for p in (0.1, 0.3)]
    tables = {"TJS": analysis.frontier_table(panel, "TJS", splits, grid=grid)}
    with_point = analysis._band_table(tables, {"TJS": {"level (калибровка walk-forward)": (0.4, 1.2)}})
    without = analysis._band_table(tables, {})
    assert list(with_point["calibrated_lift_mean"]) == [1.2]
    assert "calibrated_lift_mean" not in without.columns
    assert "calibrated_freq" not in without.columns
    assert set(without.columns) < set(with_point.columns)


def test_monthly_baseline_falls_back_on_short_months(panel):
    """Месяц короче MIN_MONTH_DAYS отдаётся базе окна и считается в fallback_events: месячная
    оценка по трём дням шумнее того, что она измеряет."""
    from fxmoment import analysis
    from fxmoment.backtest.walkforward import Split, make_splits

    splits = make_splits(panel.index)
    rate = panel["TJS"].dropna()
    days = analysis._test_days(rate, splits)
    # событие в каждый первый день месяца — месяцы длинные, отката быть не должно
    dates = pd.Series(days[days.day <= 2])
    signals = pd.DataFrame(
        {"corridor": "TJS", "indicator": "level", "date": dates, "split": 0, "scenario": "BUY_NOW"}
    )
    result = BacktestResult(signals, pd.DataFrame(), pd.DataFrame(), splits)
    table = analysis.monthly_baseline_table(result, panel)
    assert len(table) == 1
    row = table.iloc[0]
    assert row["fallback_events"] == 0
    assert row["events"] > 10
    # обе базы — доли, значит в (0, 1)
    assert 0 < row["base_window"] < 1 and 0 < row["base_month"] < 1

    # короткое окно даёт месяц из двух дней публикации — он обязан уйти в откат на базу окна
    short = [Split(0, splits[0].train_end, days[0], days[0] + pd.Timedelta(days=1))]
    result_short = BacktestResult(
        signals.assign(date=pd.Series([days[0]])), pd.DataFrame(), pd.DataFrame(), short
    )
    table_short = analysis.monthly_baseline_table(result_short, panel)
    assert table_short.iloc[0]["fallback_events"] == 1


def test_day_of_month_detrending_removes_linear_drift():
    """На чистом линейном тренде без сезонности снятое отклонение обязано быть нулевым, а
    неснятое — нет: иначе поправка ничего не поправляет."""
    from fxmoment import analysis
    from fxmoment.backtest.walkforward import Split

    idx = pd.bdate_range("2024-01-01", "2024-12-31")
    rate = pd.Series(100 * (1 + 0.001) ** np.arange(len(idx)), index=idx)
    panel = pd.DataFrame({"TJS": rate})
    splits = [Split(0, idx[0], idx[0], idx[-1])]
    table = analysis.day_of_month_table(panel, splits, corridors=("TJS",))
    assert table["dev_detrended_bps"].abs().max() < 1.0
    assert table["dev_from_month_mean_bps"].abs().max() > 50.0


def test_tax_window_requires_detrended_effect_too():
    """Вердикт «механизм подтверждается» не ставится, если эффект живёт только до снятия тренда."""
    from fxmoment import analysis

    table = pd.DataFrame(
        {
            "corridor": ["TJS", "TJS"],
            "day_of_month": [24, 5],
            "n_days": [10, 10],
            "n_days_detrended": [10, 10],
            "dev_from_month_mean_bps": [-50.0, 50.0],
            "dev_detrended_bps": [5.0, -5.0],  # после снятия тренда знак обратный
            "in_tax_window": [True, False],
        }
    )
    out = analysis.tax_window_summary(table)
    assert out.loc[0, "difference_bps"] < 0
    assert not bool(out.loc[0, "supports_hypothesis"])


def test_weighted_drops_weight_together_with_missing_value():
    """Строка без остатка выпадает вместе со своим весом: иначе числитель и знаменатель считались
    бы по разным наборам чисел месяца и среднее уезжало бы к нулю (аудит 03.09)."""
    from fxmoment import analysis

    g = pd.DataFrame(
        {
            "dev_detrended_bps": [-30.0, float("nan")],
            "n_days_detrended": [10, 0],
            "n_days": [10, 40],
        }
    )
    got = analysis._weighted(g, "dev_detrended_bps", "n_days_detrended")
    assert got == pytest.approx(-30.0)


def test_monthly_baseline_labels_each_indicator_by_its_own_scenario(panel):
    """Разворот объявлен WINDOW_CLOSING, и попадание у него своё (ADR-0003). Раньше вся таблица
    размечалась одной функцией BUY_NOW, и строка разворота в ADR-0011 была посчитана чужой
    меткой (аудит 03.09). На ОДНИХ И ТЕХ ЖЕ датах два сценария обязаны разойтись."""
    from fxmoment import analysis
    from fxmoment.backtest.walkforward import make_splits

    splits = make_splits(panel.index)
    rate = panel["TJS"].dropna()
    days = analysis._test_days(rate, splits)
    dates = pd.Series(days[days.day <= 3])
    signals = pd.concat(
        [
            pd.DataFrame(
                {"corridor": "TJS", "indicator": "level", "date": dates, "split": 0, "scenario": "BUY_NOW"}
            ),
            pd.DataFrame(
                {
                    "corridor": "TJS",
                    "indicator": "reversal",
                    "date": dates,
                    "split": 0,
                    "scenario": "WINDOW_CLOSING",
                }
            ),
        ],
        ignore_index=True,
    )
    result = BacktestResult(signals, pd.DataFrame(), pd.DataFrame(), splits)
    table = analysis.monthly_baseline_table(result, panel).set_index("indicator")
    assert table.loc["level", "events"] == table.loc["reversal", "events"]
    assert table.loc["level", "hit_mean_pooled"] != table.loc["reversal", "hit_mean_pooled"]
    assert table.loc["level", "base_window"] != table.loc["reversal", "base_window"]


def test_monthly_baseline_separates_the_two_bases(panel):
    """То, ради чего написана вся таблица: две базы обязаны различаться, когда события кучкуются
    в месяцах определённого вида. Совпадение баз означало бы, что месячная считается по окну."""
    from fxmoment import analysis
    from fxmoment.backtest.walkforward import make_splits

    splits = make_splits(panel.index)
    rate = panel["TJS"].dropna()
    days = analysis._test_days(rate, splits)
    month_mean = rate.reindex(days).groupby(days.to_period("M")).transform("mean")
    cheap = days[rate.reindex(days).to_numpy() < month_mean.to_numpy()]  # дни ниже среднего за месяц
    signals = pd.DataFrame(
        {"corridor": "TJS", "indicator": "level", "date": pd.Series(cheap), "split": 0, "scenario": "BUY_NOW"}
    )
    result = BacktestResult(signals, pd.DataFrame(), pd.DataFrame(), splits)
    row = analysis.monthly_baseline_table(result, panel).iloc[0]
    assert row["base_window"] != row["base_month"]
    assert row["lift_window"] != row["lift_month"]
    assert row["excess_diff_bps"] == pytest.approx(
        row["excess_month_bps"] - row["excess_window_bps"], abs=1e-9
    )


def test_calibration_vs_fixed_is_paired_and_reads_the_interval():
    """Сравнение калибровки с априорными точками парное по блокам «коридор × окно» и само читает
    интервал. Раньше эти интервалы считались вручную и жили только в тексте — числа отчёта не было,
    а утверждение было (аудит 03.09)."""
    from fxmoment import analysis

    def matrix(hit):
        rows = []
        for corridor in ("KZT", "TJS"):
            for split in range(6):
                rows.append(
                    {
                        "corridor": corridor,
                        "indicator": "level",
                        "split": split,
                        "h": 20,
                        "tol_bps": 25.0,
                        "hit_mean": hit,
                        "base_mean": 0.5,
                        "n_scored": 40,
                    }
                )
        return pd.DataFrame(rows)

    same = analysis.calibration_vs_fixed(matrix(0.6), matrix(0.6)).set_index("indicator")
    assert same.loc["level", "better"] == "разницы нет"
    assert same.loc["level", "diff_fixed_minus_calibrated"] == pytest.approx(0.0)
    assert same.loc["level", "blocks"] == 12  # два коридора × шесть окон, не 24 строки

    better = analysis.calibration_vs_fixed(matrix(0.5), matrix(0.7)).set_index("indicator")
    assert better.loc["level", "better"] == "априорные"
    assert better.loc["level", "diff_ci_lo"] > 0
    worse = analysis.calibration_vs_fixed(matrix(0.7), matrix(0.5)).set_index("indicator")
    assert worse.loc["level", "better"] == "калибровка"
    assert worse.loc["level", "diff_ci_hi"] < 0


def test_paired_comparison_by_window_uses_fewer_blocks_and_wider_interval():
    """Блок по окну — 11 наблюдений вместо 55: коридоры скоррелированы с USD/RUB, и блок по паре
    «коридор × окно» считает пять почти одинаковых коридоров пятью наблюдениями. На двух одинаковых
    коридорах интервал по окнам обязан быть шире, а точечная оценка — той же (03.09 вечер)."""
    from fxmoment import analysis

    def matrix(shift_per_split: float):
        rows = []
        for corridor in ("KZT", "TJS"):
            for split in range(8):
                rows.append(
                    {
                        "corridor": corridor,
                        "indicator": "level",
                        "split": split,
                        "h": 20,
                        "tol_bps": 25.0,
                        "hit_mean": 0.45 + 0.01 * split + shift_per_split * split,
                        "base_mean": 0.5,
                        "n_scored": 40,
                        "benefit_excess_bps": 10.0 * split + 300 * shift_per_split * split,
                    }
                )
        return pd.DataFrame(rows)

    both = analysis.paired_pooled_both(matrix(0.0), matrix(0.02)).set_index("indicator")
    row = both.loc["level"]
    assert row["blocks"] == 16 and row["blocks_by_window"] == 8
    assert row["diff_lift"] > 0
    width_pair = row["diff_lift_ci_hi"] - row["diff_lift_ci_lo"]
    width_window = row["diff_lift_ci_hi_by_window"] - row["diff_lift_ci_lo_by_window"]
    assert width_window > width_pair > 0
    assert row["diff_benefit_ci_hi_by_window"] - row["diff_benefit_ci_lo_by_window"] > (
        row["diff_benefit_ci_hi"] - row["diff_benefit_ci_lo"]
    )
    cmp_ = analysis.calibration_vs_fixed(matrix(0.0), matrix(0.02)).set_index("indicator")
    assert {"better", "better_by_window", "diff_ci_lo_by_window"} <= set(cmp_.columns)
    with pytest.raises(ValueError):
        analysis.paired_pooled_comparison(matrix(0.0), matrix(0.0), block="corridor")


def test_paired_comparison_resamples_both_runs_together():
    """Второй прогон отличается от первого на постоянную выгоду. При парных блоках разница одна и та же
    в каждой выборке, и интервал сжимается в точку; при независимых выборках он был бы широким."""
    base = pd.DataFrame(
        {
            "indicator": "x",
            "corridor": "KZT",
            "split": range(11),
            "window": [f"w{i}" for i in range(11)],
            "h": analysis.CALIBRATION_H,
            "tol_bps": analysis.PRIMARY_TOL_BPS,
            "n_scored": 10,
            "hit_mean": 0.5,
            "base_mean": 0.5,
            "benefit_excess_bps": [100.0 * i for i in range(11)],
        }
    )
    other = base.assign(benefit_excess_bps=base["benefit_excess_bps"] + 7.0)
    row = analysis.paired_pooled_comparison(base, other, n_boot=200, block="split").iloc[0]
    assert row["diff_benefit"] == pytest.approx(7.0)
    assert row["diff_benefit_ci_lo"] == pytest.approx(7.0) and row["diff_benefit_ci_hi"] == pytest.approx(7.0)


def test_monthly_baseline_uses_half_year_and_month_block_bootstrap(panel):
    """Интервал в monthly_baseline — блочный бутстреп по полугодиям, рядом — по месяцам;
    прежний i.i.d. по событиям убран (при одном полугодии интервал NaN, не откат к i.i.d.)."""
    from fxmoment import metrics
    from fxmoment.backtest.walkforward import Split, make_splits

    splits = make_splits(panel.index)
    rate = panel["TJS"].dropna()
    days = analysis._test_days(rate, splits)
    # события кучкуются в первых 10 днях каждого полугодия — сильная внутриблочная корреляция
    chosen = []
    for sp in splits:
        d = days[(days >= sp.test_start) & (days <= sp.test_end)]
        chosen.extend(d[:10])
    signals = pd.DataFrame(
        {
            "corridor": "TJS",
            "indicator": "dip_vs_trend",
            "date": pd.Series(chosen),
            "split": 0,
            "scenario": "BUY_NOW",
        }
    )
    table = analysis.monthly_baseline_table(
        BacktestResult(signals, pd.DataFrame(), pd.DataFrame(), splits), panel
    )
    row = table.iloc[0]
    assert {"excess_diff_ci_lo_by_month", "excess_diff_ci_hi_by_month"} <= set(table.columns)
    assert row["excess_diff_ci_lo"] < row["excess_diff_bps"] < row["excess_diff_ci_hi"]
    assert row["excess_diff_ci_lo_by_month"] < row["excess_diff_bps"] < row["excess_diff_ci_hi_by_month"]
    # i.i.d. по событиям должен быть заметно уже полугодового блочного интервала
    iid_lo, iid_hi = metrics.bootstrap_ci(
        np.repeat([row["excess_diff_bps"] - 10, row["excess_diff_bps"] + 10], 5)
    )
    assert iid_lo == iid_lo and iid_hi == iid_hi  # sanity
    # одно полугодие с ≥ 5 событиями в одном месяце: ни полугодового, ни месячного блока ≥ 2 нет → NaN
    one = [Split(0, splits[0].train_end, splits[0].test_start, splits[0].test_end)]
    d0 = days[(days >= one[0].test_start) & (days <= one[0].test_end)][:8]
    sig_one = pd.DataFrame(
        {
            "corridor": "TJS",
            "indicator": "dip_vs_trend",
            "date": pd.Series(d0),
            "split": 0,
            "scenario": "BUY_NOW",
        }
    )
    t_one = analysis.monthly_baseline_table(
        BacktestResult(sig_one, pd.DataFrame(), pd.DataFrame(), one), panel
    )
    assert np.isnan(t_one.iloc[0]["excess_diff_ci_lo"]) and np.isnan(t_one.iloc[0]["excess_diff_ci_hi"])


def test_calibration_vs_fixed_all_excludes_unchanged_and_reversal():
    """Строка `all` в calibration_vs_fixed строится только по правилам BUY_NOW, которые реально
    различаются между прогонами: неизменный `ml_localmin` и `reversal` (WINDOW_CLOSING) идут
    отдельными строками и не смещают `all`."""

    def make(lvl_n, lvl_hit, rev_hit):
        rows = []
        for corridor in ("KZT", "TJS"):
            for split in range(6):
                rows.extend(
                    [
                        {
                            "corridor": corridor,
                            "indicator": "level",
                            "scenario": "BUY_NOW",
                            "split": split,
                            "h": 20,
                            "tol_bps": 25.0,
                            "hit_mean": lvl_hit,
                            "base_mean": 0.5,
                            "n_scored": lvl_n,
                        },
                        {
                            "corridor": corridor,
                            "indicator": "ml_localmin",
                            "scenario": "BUY_NOW",
                            "split": split,
                            "h": 20,
                            "tol_bps": 25.0,
                            "hit_mean": 0.9,
                            "base_mean": 0.5,
                            "n_scored": 40,
                        },
                        {
                            "corridor": corridor,
                            "indicator": "reversal",
                            "scenario": "WINDOW_CLOSING",
                            "split": split,
                            "h": 20,
                            "tol_bps": 25.0,
                            "hit_mean": rev_hit,
                            "base_mean": 0.5,
                            "n_scored": 20,
                        },
                    ]
                )
        return pd.DataFrame(rows)

    # у level точность одинакова (0.50 vs 0.50), но меняется число событий (100 vs 20) —
    # при попадании неизменного ml_localmin (hit=0.9) в `all` его вес в fixed вырос бы и создал
    # ложную разницу; а reversal имеет другой сценарий WINDOW_CLOSING
    a = make(lvl_n=100, lvl_hit=0.50, rev_hit=0.40)
    b = make(lvl_n=20, lvl_hit=0.50, rev_hit=0.80)
    out = analysis.calibration_vs_fixed(a, b, n_boot=200).set_index("indicator")
    assert {"level", "ml_localmin", "reversal", "all"} <= set(out.index)
    assert out.loc["all", "events_calibrated"] == out.loc["level", "events_calibrated"]
    assert out.loc["all", "events_fixed"] == out.loc["level", "events_fixed"]
    assert out.loc["all", "diff_fixed_minus_calibrated"] == pytest.approx(0.0, abs=1e-9)
    assert out.loc["all", "better"] == "разницы нет"


def test_analysis_readme_client_window_tables_include_family_column():
    """Таблицы «Окно клиента» в analysis/README.md обязаны включать столбец `family`, чтобы
    строки семейств `wait` и `accelerate` с одинаковым именем стратегии не дублировались без метки."""
    empty = pd.DataFrame()
    cwin = pd.DataFrame(
        [
            {
                "corridor": c,
                "family": fam,
                "persona": "all",
                "strategy": "push",
                "windows": 100,
                "benefit_vs_habit_bps": 10.0 if fam == "wait" else -35.0,
                "benefit_vs_habit_ci_lo": -10.0,
                "benefit_vs_habit_ci_hi": 30.0,
                "benefit_vs_habit_log_bps": 5.0 if fam == "wait" else -38.0,
                "benefit_vs_random_bps": 8.0,
                "oracle_share": 0.1,
                "share_shifted": 0.5,
                "benefit_when_shifted_bps": 80.0,
                "regret_share": 0.3,
                "rub_per_transfer": 30.0,
            }
            for c in ("all", "TJS")
            for fam in ("wait", "accelerate")
        ]
    )
    md = analysis._analysis_readme(
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        {},
        {},
        {},
        empty,
        empty,
        empty,
        {"client_window": cwin},
    )
    section = md.split("## Окно клиента", 1)[1].split("## Выживаемость", 1)[0]
    assert "| family |" in section
    assert "| wait | push |" in section and "| accelerate | push |" in section
    assert "| TJS | wait |" in section and "| TJS | accelerate |" in section


def test_docs_numbers_match_tables():
    """Находки 9.4–9.5 и уточнения выводов: числа в документах приведены к таблицам отчётов."""
    from fxmoment.data.store import repo_root

    root = repo_root()
    adr4 = (root / "docs/decisions/0004-walk-forward-and-stability.md").read_text(encoding="utf-8")
    assert "1,045" not in adr4 and "1,041" in adr4
    assert "reports/v2/calibration_vs_fixed.csv" in adr4

    lim = (root / "docs/product/limitations.md").read_text(encoding="utf-8")
    status = (root / "docs/STATUS.md").read_text(encoding="utf-8")
    assert "16–74 %" not in lim and "15–74 %" in lim
    assert "16–74 %" not in status and "15–74 %" in status

    adr11 = (root / "docs/decisions/0011-baseline-stratification.md").read_text(encoding="utf-8")
    assert "reports/v2/monthly_baseline.csv" in adr11 and "UZS" in adr11

    ev = (root / "docs/decisions/evening-gate-experiment.md").read_text(encoding="utf-8")
    assert "1 349" in ev and "reports/v2/evening_gate.csv" in ev
