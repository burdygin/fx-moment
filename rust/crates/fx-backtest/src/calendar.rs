//! Календарное правило той же меркой и на тех же окнах, что индикаторы.

use fx_domain::{Corridor, Horizon, RateSeries, Scenario, Tolerance};
use fx_eval::{Base, Metrics, Split, evaluate};
use fx_indicators::calendar::{CALENDAR_RULES, CalendarRule};
use fx_indicators::observe;

#[derive(Debug, Clone, PartialEq)]
pub struct CalendarRow {
    pub rule: CalendarRule,
    pub corridor: Corridor,
    pub split: Split,
    pub h: Horizon,
    pub tolerance: Tolerance,
    pub metrics: Metrics,
}

/// Правила × окна для одного коридора, на горизонте калибровки и рабочем допуске.
/// Считаются только переданные окна.
pub fn calendar_matrix(
    corridor: Corridor,
    series: &RateSeries,
    splits: &[Split],
) -> Vec<CalendarRow> {
    let len = splits.last().map_or(0, |s| series.count_until(s.test.last));
    let (h, tolerance) = (Horizon::CALIBRATION, Tolerance::PRIMARY);
    let mut rows = Vec::new();
    for rule in CALENDAR_RULES {
        let events: Vec<usize> = observe(rule.extractor(), series, len)
            .into_iter()
            .enumerate()
            .filter_map(|(i, fired)| fired.then_some(i))
            .collect();
        for &split in splits {
            let metrics = evaluate(
                series,
                &events,
                Scenario::BuyNow,
                h,
                split.test,
                tolerance,
                Base::Window,
            );
            rows.push(CalendarRow {
                rule,
                corridor,
                split,
                h,
                tolerance,
                metrics,
            });
        }
    }
    rows
}
