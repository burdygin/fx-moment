//! Каждый индикатор на синтетическом ряду и проверка каузальности: срез равен полному прогону.

// вспомогательные функции тестов тоже вправе падать на unwrap
#![allow(clippy::unwrap_used)]

use fx_domain::{PubDate, Rate, RateSeries};
use fx_indicators::calendar::{CALENDAR_RULES, Mode};
use fx_indicators::dip::Dip;
use fx_indicators::level::Level;
use fx_indicators::momentum::Momentum;
use fx_indicators::reversal::Reversal;
use fx_indicators::seasonality::Seasonality;
use fx_indicators::{Hit, RollingMean, RollingStd, Rule, label, observe, scan, storm};

/// Ряд по 28 дней в месяце, начиная с января 2015.
fn series(rates: impl IntoIterator<Item = f64>) -> RateSeries {
    let points = rates.into_iter().enumerate().map(|(i, v)| {
        let date = PubDate::new(
            2015 + (i / 336) as i16,
            (i / 28 % 12) as u8 + 1,
            (i % 28) as u8 + 1,
        );
        (date.unwrap(), Rate::new(v).unwrap())
    });
    RateSeries::new(points).unwrap()
}

fn wave(n: usize) -> RateSeries {
    series((0..n).map(|i| 10.0 + (i as f64 * 0.37).sin() + (i as f64 * 0.031).cos() * 2.0))
}

fn run<R: Rule>(rule: R, data: &RateSeries) -> Vec<Hit> {
    scan(rule, &observe(R::extractor(rule.key()), data, data.len()))
}

fn days(hits: &[Hit]) -> Vec<usize> {
    hits.iter().map(|h| h.at).collect()
}

#[test]
fn momentum_counts_the_streak() {
    let data = series([10.0, 9.0, 8.0, 7.0, 6.0, 8.0, 7.0, 6.0]);
    let hits = run(Momentum { n: 2, rearm: 2 }, &data);
    assert_eq!(days(&hits), [2, 4, 7]);
    assert_eq!(hits[1].strength.get(), 1.0);
}

#[test]
fn level_dip_and_reversal_fire_at_the_right_places() {
    let falling = series([5.0, 6.0, 7.0, 8.0, 4.0, 9.0]);
    let level = Level {
        window: 5,
        pct: 0.2,
        stall_days: 0,
        rearm: 1,
    };
    assert_eq!(days(&run(level, &falling)), [4]);

    let dip = Dip {
        span: 2,
        window: 3,
        pct: 0.34,
        rearm: 1,
    };
    assert_eq!(days(&run(dip, &falling)), [4]);

    let turn = series([9.0, 8.0, 7.0, 7.5, 7.6]);
    let reversal = Reversal {
        window: 3,
        rise_bps: 50,
        max_days_since_min: 1,
        rearm: 1,
    };
    assert_eq!(days(&run(reversal, &turn)), [3]);
}

#[test]
fn seasonality_uses_completed_years_only() {
    // каждый декабрь дешевле января: в конце декабря следующего года сигнал появляется
    let data = series((0..336 * 6).map(|i| if i / 28 % 12 == 0 { 11.0 } else { 10.0 }));
    let rule = Seasonality {
        min_share: 0.7,
        min_years: 3,
        from_day: 24,
        rearm: 20,
    };
    let hits = run(rule, &data);
    let first = hits[0].at;
    // разогрев кончается раньше первого сигнала: три пары есть уже для февраля, но он не дешевле
    let warm = data.dates()[rule.warmup(data.dates())];
    assert_eq!((warm.year(), warm.month(), warm.day()), (2018, 1, 24));
    let date = data.dates()[first];
    assert_eq!((date.year(), date.month(), date.day()), (2018, 12, 24));
}

#[test]
fn calendar_rule_first_and_all() {
    let data = wave(56);
    for rule in CALENDAR_RULES {
        let events = observe(rule.extractor(), &data, data.len());
        let count = events.iter().filter(|e| **e).count();
        let width = usize::from(rule.to_day.min(28) - rule.from_day) + 1;
        let expected = if rule.mode == Mode::First { 1 } else { width };
        assert_eq!(count, 2 * expected, "{}", rule.label());
    }
}

/// Инвариант 1: значение на день T не зависит от того, что было после T.
#[test]
fn prefix_of_the_series_gives_the_same_answers() {
    fn same<R: Rule>(data: &RateSeries, cut: usize) {
        for rule in R::grid() {
            let full = run(rule, data);
            let part = run(rule, &data.truncated(cut));
            let head: Vec<Hit> = full.into_iter().filter(|h| h.at < cut).collect();
            assert_eq!(part, head, "{}", label(rule));
        }
    }
    let data = wave(900);
    for cut in [300, 601] {
        same::<Momentum>(&data, cut);
        same::<Level>(&data, cut);
        same::<Dip>(&data, cut);
        same::<Reversal>(&data, cut);
        same::<Seasonality>(&data, cut);
        let full = observe(storm::Extractor::default(), &data, data.len());
        let part = observe(
            storm::Extractor::default(),
            &data.truncated(cut),
            data.len(),
        );
        assert_eq!(part[..], full[..cut]);
    }
}

#[test]
fn rolling_statistics_match_direct_computation() {
    let values: Vec<f64> = (0..400).map(|i| (i as f64 * 0.7).sin() * 3.0).collect();
    let (mut mean, mut std) = (RollingMean::new(20), RollingStd::new(20));
    for (i, v) in values.iter().enumerate() {
        let (m, s) = (mean.push(*v), std.push(*v));
        if i < 19 {
            assert!(m.is_nan() && s.is_nan());
            continue;
        }
        let w = &values[i - 19..=i];
        let direct = w.iter().sum::<f64>() / 20.0;
        let spread = (w.iter().map(|x| (x - direct).powi(2)).sum::<f64>() / 19.0).sqrt();
        assert!((m - direct).abs() < 1e-12 && (s - spread).abs() < 1e-12);
    }
}

#[test]
fn label_matches_the_python_form() {
    let rule = Dip {
        span: 80,
        window: 250,
        pct: 0.2,
        rearm: 3,
    };
    assert_eq!(
        label(rule),
        "dip_vs_trend(pct=0.2,rearm=3,span=80,window=250)"
    );
}
