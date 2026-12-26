//! Метрики сигнала на одном коридоре, окне и горизонте. Интервалы бутстрепа не перенесены: они
//! зависят от генератора numpy.

use std::collections::BTreeSet;
use std::ops::Range;

use fx_domain::{Bps, Horizon, MonthId, PubDate, RateSeries, Scenario, Tolerance};

use crate::Window;
use crate::labels::{self, Reading};
use crate::stats::{group_means, mean, sum};

/// Дней ожидания во «второй базе» продукта.
const WAIT_DAYS: usize = 5;
/// Месяц с меньшим числом размеченных дней берёт базу окна (ADR-0011).
const MIN_MONTH_DAYS: usize = 5;
/// Промежуток, при котором сигнал считается серией.
const SERIES_GAP: usize = 3;

/// С чем сравнивать событие «по среднему» и по выгоде.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Base {
    /// Все дни окна (ADR-0003).
    Window,
    /// Дни того же календарного месяца (ADR-0011).
    Month,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metrics {
    pub n_events: usize,
    pub n_scored: usize,
    pub hit_rate: Option<f64>,
    pub base_rate: Option<f64>,
    pub lift: Option<f64>,
    pub hit_mean: Option<f64>,
    pub base_mean: Option<f64>,
    pub lift_mean: Option<f64>,
    pub benefit_fwd_bps: Option<Bps>,
    pub benefit_random_day_bps: Option<Bps>,
    pub benefit_excess_bps: Option<Bps>,
    pub benefit_sym_bps: Option<Bps>,
    pub vs_wait5_bps: Option<Bps>,
    pub freq_per_week: Option<f64>,
    pub clumpiness: Clumpiness,
}

/// Исходы, усечённые концом тестового окна: по ним ранжируется следующее окно (ADR-0006).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trunc {
    pub hit_mean: Option<f64>,
    pub base_mean: Option<f64>,
    pub n_scored: usize,
    pub lift_mean: Option<f64>,
    pub benefit_excess: Option<Bps>,
    pub base_mean_month: Option<f64>,
    pub benefit_excess_month: Option<Bps>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Clumpiness {
    pub share_series: Option<f64>,
    pub cv_gaps: Option<f64>,
    pub longest_gap_days: Option<f64>,
    pub empty_month_share: Option<f64>,
}

/// События в неделю по календарной длине отрезка [start, end] включительно.
pub fn frequency_per_week(events: usize, start: PubDate, end: PubDate) -> Option<f64> {
    let days = start.days_until(end) + 1;
    (days >= 1).then_some(events as f64 / (days as f64 / 7.0))
}

/// Кучность событий `events` (позиции в ряду) внутри дней окна `days`.
pub fn clumpiness(dates: &[PubDate], days: Range<usize>, events: &[usize]) -> Clumpiness {
    let window = &dates[days];
    let (Some(&first), Some(&last)) = (window.first(), window.last()) else {
        return Clumpiness {
            share_series: None,
            cv_gaps: None,
            longest_gap_days: None,
            empty_month_share: None,
        };
    };
    if events.is_empty() {
        return Clumpiness {
            share_series: None,
            cv_gaps: None,
            longest_gap_days: Some(first.days_until(last) as f64),
            empty_month_share: Some(1.0),
        };
    }
    let gaps: Vec<f64> = events.windows(2).map(|p| (p[1] - p[0]) as f64).collect();
    let share = mean(
        &gaps
            .iter()
            .map(|g| f64::from(u8::from(*g <= SERIES_GAP as f64)))
            .collect::<Vec<_>>(),
    )
    .unwrap_or(0.0);
    let cv = mean(&gaps).filter(|m| *m > 0.0).map(|m| {
        let squares: Vec<f64> = gaps.iter().map(|g| (g - m) * (g - m)).collect();
        (sum(&squares) / gaps.len() as f64).sqrt() / m
    });
    let mut previous = first;
    let mut longest = 0;
    for date in events.iter().map(|&i| dates[i]).chain([last]) {
        longest = longest.max(previous.days_until(date));
        previous = date;
    }
    let months = first.month_id().span_to(last.month_id());
    let busy: BTreeSet<MonthId> = events.iter().map(|&i| dates[i].month_id()).collect();
    Clumpiness {
        share_series: Some(share),
        cv_gaps: cv,
        longest_gap_days: Some(longest as f64),
        empty_month_share: Some((months - busy.len().min(months)) as f64 / months as f64),
    }
}

/// Значения `value` на позициях, где они есть.
fn present(at: impl IntoIterator<Item = usize>, value: impl Fn(usize) -> Option<f64>) -> Vec<f64> {
    at.into_iter().filter_map(value).collect()
}

fn ratio(hit: Option<f64>, base: Option<f64>) -> Option<f64> {
    match (hit, base) {
        (Some(h), Some(b)) if b > 0.0 => Some(h / b),
        _ => None,
    }
}

/// Средняя база случайного дня для событий `scored`.
fn base_of(
    dates: &[PubDate],
    days: Range<usize>,
    scored: &[usize],
    value: impl Fn(usize) -> Option<f64>,
    base: Base,
) -> Option<f64> {
    let window_base = mean(&present(days.clone(), &value));
    match base {
        Base::Window => window_base,
        Base::Month => {
            let months =
                group_means(days.filter_map(|i| value(i).map(|v| (dates[i].month_id(), v))));
            let per_event: Vec<f64> = scored
                .iter()
                .filter_map(|&i| match months.get(&dates[i].month_id()) {
                    Some(&(m, count)) if count >= MIN_MONTH_DAYS => Some(m),
                    _ => window_base,
                })
                .collect();
            mean(&per_event)
        }
    }
}

/// Метрики событий `events` (позиции в `series` по возрастанию; вне окна — отбрасываются).
/// Исходы берутся из всего `series`: чтобы усечь их концом окна, передайте усечённый ряд.
pub fn evaluate(
    series: &RateSeries,
    events: &[usize],
    scenario: Scenario,
    h: Horizon,
    window: Window,
    tolerance: Tolerance,
    base: Base,
) -> Metrics {
    let (rates, dates) = (series.rates(), series.dates());
    let days = window.positions(series);
    let inside: Vec<usize> = events
        .iter()
        .copied()
        .filter(|i| days.contains(i))
        .collect();
    let flag = |reading: Reading| {
        move |i: usize| {
            labels::hit(rates, i, scenario, h, tolerance, reading).map(|b| f64::from(u8::from(b)))
        }
    };

    let hits = present(inside.iter().copied(), flag(Reading::Min));
    let base_rate = mean(&present(days.clone(), flag(Reading::Min)));
    let hit_rate = mean(&hits);

    let scored_mean: Vec<usize> = inside
        .iter()
        .copied()
        .filter(|&i| flag(Reading::Mean)(i).is_some())
        .collect();
    let hit_mean = mean(&present(scored_mean.iter().copied(), flag(Reading::Mean)));
    let base_mean = match base {
        Base::Month if scored_mean.is_empty() => None,
        _ => base_of(dates, days.clone(), &scored_mean, flag(Reading::Mean), base),
    };

    let forward = |i| labels::benefit_forward(rates, i, h).map(Bps::get);
    let scored_benefit: Vec<usize> = inside
        .iter()
        .copied()
        .filter(|&i| forward(i).is_some())
        .collect();
    let benefit = mean(&present(scored_benefit.iter().copied(), forward));
    let random_day = match base {
        Base::Month if scored_benefit.is_empty() => None,
        _ => base_of(dates, days.clone(), &scored_benefit, forward, base),
    };
    let symmetric = present(inside.iter().copied(), |i| {
        labels::benefit_symmetric(rates, i, h).map(Bps::get)
    });
    let waiting = present(inside.iter().copied(), |i| {
        labels::wait_benefit(rates, i, WAIT_DAYS).map(Bps::get)
    });

    let bps = |v: Option<f64>| v.and_then(|v| Bps::new(v).ok());
    let end = dates.last().map_or(window.last, |d| window.last.min(*d));
    Metrics {
        n_events: inside.len(),
        n_scored: hits.len(),
        hit_rate,
        base_rate,
        lift: ratio(hit_rate, base_rate),
        hit_mean,
        base_mean,
        lift_mean: ratio(hit_mean, base_mean),
        benefit_fwd_bps: bps(benefit),
        benefit_random_day_bps: bps(random_day),
        benefit_excess_bps: bps(benefit.zip(random_day).map(|(b, r)| b - r)),
        benefit_sym_bps: bps(mean(&symmetric)),
        vs_wait5_bps: bps(mean(&waiting)),
        freq_per_week: frequency_per_week(inside.len(), window.start, end),
        clumpiness: clumpiness(dates, days, &inside),
    }
}

impl Trunc {
    /// Те же метрики на ряде, обрезанном концом окна, с обеими базами.
    pub fn evaluate(
        series: &RateSeries,
        events: &[usize],
        scenario: Scenario,
        h: Horizon,
        window: Window,
        tolerance: Tolerance,
    ) -> Self {
        let upto = series.truncated(series.count_until(window.last));
        let on = |base| evaluate(&upto, events, scenario, h, window, tolerance, base);
        let (by_window, by_month) = (on(Base::Window), on(Base::Month));
        Self {
            hit_mean: by_window.hit_mean,
            base_mean: by_window.base_mean,
            n_scored: by_window.n_scored,
            lift_mean: by_window.lift_mean,
            benefit_excess: by_window.benefit_excess_bps,
            base_mean_month: by_month.base_mean,
            benefit_excess_month: by_month.benefit_excess_bps,
        }
    }
}
