//! Сводка стенда: медианы по коридорам и окнам, объединённый lift и регулярность.

use std::collections::BTreeSet;

use fx_domain::{Corridor, PubDate};
use fx_eval::{Metrics, stats};

use crate::StandRun;

#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub lift_med_corr_median: Option<f64>,
    pub lift_med_corr_min: Option<f64>,
    pub lift_pooled: Option<f64>,
    pub lift_win_median_all: Option<f64>,
    pub share_windows_lift_gt1: Option<f64>,
    pub benefit_excess_med: Option<f64>,
    pub fpw: Option<f64>,
    pub n_events: usize,
    pub clump_share: Option<f64>,
    pub empty_month_share: Option<f64>,
    pub longest_gap: Option<f64>,
    pub share_weeks_any: f64,
    pub share_2weeks_any: f64,
    pub share_4weeks_any: f64,
    pub longest_gap_any: i64,
    pub gaps_over_30: usize,
    pub gaps_over_60: usize,
    pub longest_gap_corr_max: i64,
}

fn present<'a>(
    rows: impl IntoIterator<Item = &'a Metrics>,
    value: impl Fn(&Metrics) -> Option<f64>,
) -> Vec<f64> {
    rows.into_iter().filter_map(value).collect()
}

/// Промежутки между соседними датами, включая края отрезка.
fn gaps(events: &[PubDate], start: PubDate, end: PubDate) -> Vec<i64> {
    let mut previous = start;
    events
        .iter()
        .chain([&end])
        .map(|&date| {
            let gap = previous.days_until(date);
            previous = date;
            gap
        })
        .collect()
}

pub fn summarize(run: &StandRun) -> Option<Summary> {
    let start = run.rows.first()?.split.test.start;
    let end = run.rows.last()?.split.test.last;
    let all = || run.rows.iter().map(|r| &r.metrics);
    let per_corridor: Vec<f64> = Corridor::ALL
        .iter()
        .filter_map(|&c| {
            let rows = run
                .rows
                .iter()
                .filter(|r| r.corridor == c)
                .map(|r| &r.metrics);
            stats::median(&present(rows, |m| m.lift_mean))
        })
        .collect();
    let pooled = |value: fn(&Metrics) -> Option<f64>| {
        let terms: Vec<f64> = all()
            .filter_map(|m| value(m).map(|v| v * m.n_scored as f64))
            .collect();
        stats::sum(&terms) / all().map(|m| m.n_scored).sum::<usize>() as f64
    };
    let lift = pooled(|m| m.hit_mean) / pooled(|m| m.base_mean);

    let union: BTreeSet<PubDate> = run.events.values().flatten().copied().collect();
    let union: Vec<PubDate> = union.into_iter().collect();
    // недели с понедельника по воскресенье, как period "W"
    let week = |date: PubDate| {
        let origin = start.days_until(date) + i64::from(start.weekday());
        origin.div_euclid(7)
    };
    let weeks = week(end) + 1;
    let busy: BTreeSet<i64> = union.iter().map(|&d| week(d)).collect();
    let flags: Vec<bool> = (0..weeks).map(|w| busy.contains(&w)).collect();
    let share = |size: usize| {
        let chunks: Vec<bool> = flags.chunks(size).map(|c| c.contains(&true)).collect();
        chunks.iter().filter(|c| **c).count() as f64 / chunks.len() as f64
    };
    let any = gaps(&union, start, end);
    Some(Summary {
        lift_med_corr_median: stats::median(&per_corridor),
        lift_med_corr_min: per_corridor.iter().copied().reduce(f64::min),
        lift_pooled: lift.is_finite().then_some(lift),
        lift_win_median_all: stats::median(&present(all(), |m| m.lift_mean)),
        share_windows_lift_gt1: stats::mean(
            &all()
                .map(|m| f64::from(u8::from(m.lift_mean.is_some_and(|l| l > 1.0))))
                .collect::<Vec<_>>(),
        ),
        benefit_excess_med: stats::median(&present(all(), |m| {
            m.benefit_excess_bps.map(|b| b.get())
        })),
        fpw: stats::mean(&present(all(), |m| m.freq_per_week)),
        n_events: all().map(|m| m.n_events).sum(),
        clump_share: stats::mean(&present(all(), |m| m.clumpiness.share_series)),
        empty_month_share: stats::mean(&present(all(), |m| m.clumpiness.empty_month_share)),
        longest_gap: stats::median(&present(all(), |m| m.clumpiness.longest_gap_days)),
        share_weeks_any: share(1),
        share_2weeks_any: share(2),
        share_4weeks_any: share(4),
        longest_gap_any: any.iter().copied().max().unwrap_or(0),
        gaps_over_30: any.iter().filter(|g| **g > 30).count(),
        gaps_over_60: any.iter().filter(|g| **g > 60).count(),
        longest_gap_corr_max: run
            .events
            .values()
            .flat_map(|dates| gaps(dates, start, end))
            .max()
            .unwrap_or(0),
    })
}
