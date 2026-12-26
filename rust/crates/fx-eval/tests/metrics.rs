// вспомогательные функции тестов тоже вправе падать на unwrap
#![allow(clippy::unwrap_used)]

use fx_domain::{Horizon, MonthId, PubDate, Rate, RateSeries, Scenario, Tolerance};
use fx_eval::labels::{self, Reading};
use fx_eval::{Base, Window, WindowError, evaluate, make_splits, stats};

fn day(i: usize) -> PubDate {
    PubDate::new(
        2020 + (i / 336) as i16,
        (i / 28 % 12) as u8 + 1,
        (i % 28) as u8 + 1,
    )
    .unwrap()
}

fn series(values: &[f64]) -> RateSeries {
    RateSeries::new(
        values
            .iter()
            .enumerate()
            .map(|(i, v)| (day(i), Rate::new(*v).unwrap())),
    )
    .unwrap()
}

#[test]
fn outcomes_are_unknown_until_the_horizon_closes() {
    let data = series(&[10.0, 11.0, 9.0, 12.0]);
    let rates = data.rates();
    let hit = |at, reading| {
        labels::hit(
            rates,
            at,
            Scenario::BuyNow,
            Horizon::H3,
            Tolerance::ZERO,
            reading,
        )
    };
    assert_eq!(hit(0, Reading::Min), Some(false));
    assert_eq!(hit(0, Reading::Mean), Some(true));
    assert_eq!(hit(1, Reading::Min), None);
    assert_eq!(labels::future_mean(rates, 0, Horizon::H3), Some(32.0 / 3.0));
}

#[test]
fn evaluate_compares_events_with_the_random_day() {
    let values: Vec<f64> = (0..60).map(|i| 10.0 + f64::from(i % 2)).collect();
    let data = series(&values);
    let window = Window {
        start: day(0),
        last: day(59),
    };
    let m = evaluate(
        &data,
        &[0, 2, 4],
        Scenario::BuyNow,
        Horizon::H1,
        window,
        Tolerance::ZERO,
        Base::Window,
    );
    assert_eq!((m.n_events, m.n_scored), (3, 3));
    assert_eq!(m.hit_rate, Some(1.0));
    assert_eq!(m.base_rate, Some(30.0 / 59.0));
    assert_eq!(m.clumpiness.share_series, Some(1.0));
    let none = evaluate(
        &data,
        &[],
        Scenario::BuyNow,
        Horizon::H1,
        window,
        Tolerance::ZERO,
        Base::Month,
    );
    assert_eq!(
        (none.hit_mean, none.base_mean, none.lift_mean),
        (None, None, None)
    );
}

#[test]
fn splits_keep_the_purge_gap() {
    let axis: Vec<PubDate> = (0..700).map(day).collect();
    let splits = make_splits(&axis, MonthId::new(2021, 1)).unwrap();
    assert_eq!(splits.len(), 2);
    assert_eq!(splits[0].train_end, axis[336 - 21]);
    assert_eq!(splits[0].test.to_string(), "2021-01…2021-06");
    assert_eq!(
        make_splits(&axis[..350], MonthId::new(2021, 1)),
        Err(WindowError::FirstTooShort)
    );
    assert_eq!(
        make_splits(&axis, MonthId::new(2020, 1)),
        Err(WindowError::NoHistory)
    );
}

#[test]
fn pairwise_sum_and_median() {
    let values: Vec<f64> = (1..=1000).map(f64::from).collect();
    assert_eq!(stats::sum(&values), 500_500.0);
    assert_eq!(stats::median(&[3.0, 1.0, 2.0, 10.0]), Some(2.5));
    assert_eq!(stats::median(&[]), None);
}
