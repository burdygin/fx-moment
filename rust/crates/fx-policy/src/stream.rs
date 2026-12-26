//! Оценка итогового потока (`combine/evaluate.py`). История отправок переходит через окна.

use fx_backtest::{Grid, MatrixRow, SignalRow};
use fx_domain::{Corridor, Horizon, Panel, Scenario, Tolerance};
use fx_eval::{Base, Clumpiness, Metrics, Split, clumpiness, evaluate, frequency_per_week};
use fx_indicators::{observe, storm};

use crate::{Candidate, Decision, PolicyParams, apply, rank_from_history};

#[derive(Debug, Clone, PartialEq)]
pub struct StreamRow {
    pub corridor: Corridor,
    pub split: Split,
    pub scenario: Scenario,
    pub sent_total: usize,
    pub h: Horizon,
    pub tolerance: Tolerance,
    pub metrics: Metrics,
}

/// Форма потока коридора в окне: все пуши вместе.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeRow {
    pub corridor: Corridor,
    pub split: Split,
    pub pushes: usize,
    pub storm_days: usize,
    pub storm_blocked: usize,
    pub freq_per_week: Option<f64>,
    pub clumpiness: Clumpiness,
}

#[derive(Debug, Default)]
pub struct Stream {
    /// Решение по каждому событию, в порядке `signals`.
    pub decisions: Vec<(usize, Decision)>,
    pub matrix: Vec<StreamRow>,
    pub shape: Vec<ShapeRow>,
}

/// Поток одного коридора. `signals` — события этого коридора по (дата, имя индикатора), каждое
/// на дне его ряда; первое число пары решения — номер события в `signals`.
pub fn evaluate_stream(
    corridor: Corridor,
    panel: &Panel,
    splits: &[Split],
    signals: &[SignalRow],
    matrix: &[MatrixRow],
    params: PolicyParams,
    grid: Grid,
) -> Stream {
    let series = panel.series(corridor.currency());
    let len = splits.last().map_or(0, |s| series.count_until(s.test.last));
    let storm = observe(storm::Extractor::default(), series, len);
    let mut history = Vec::new();
    let mut out = Stream::default();
    for &split in splits {
        let (index, candidates): (Vec<usize>, Vec<Candidate>) = signals
            .iter()
            .enumerate()
            .filter(|(_, s)| s.corridor == corridor && s.split == split.id)
            .filter_map(|(i, s)| {
                let candidate = Candidate {
                    at: series.position(s.date)?,
                    indicator: s.indicator,
                    scenario: s.scenario,
                    strength: s.strength,
                };
                Some((i, candidate))
            })
            .unzip();
        let ranking = rank_from_history(matrix, corridor, split.id);
        let decisions = apply(&candidates, &ranking, params, &mut history, &storm);
        out.decisions
            .extend(index.into_iter().zip(decisions.iter().copied()));

        let sent: Vec<(usize, Scenario)> = candidates
            .iter()
            .zip(&decisions)
            .filter_map(|(c, d)| match d {
                Decision::Sent(scenario) => Some((c.at, *scenario)),
                _ => None,
            })
            .collect();
        let days = split.test.positions(series);
        let pushed: Vec<usize> = sent.iter().map(|s| s.0).collect();
        let end = series
            .last_date()
            .map_or(split.test.last, |d| split.test.last.min(d));
        out.shape.push(ShapeRow {
            corridor,
            split,
            pushes: pushed.len(),
            storm_days: days.clone().filter(|&i| storm[i]).count(),
            storm_blocked: decisions.iter().filter(|d| **d == Decision::Storm).count(),
            freq_per_week: frequency_per_week(pushed.len(), split.test.start, end),
            clumpiness: clumpiness(series.dates(), days, &pushed),
        });
        for &scenario in Scenario::ALL {
            let events: Vec<usize> = sent
                .iter()
                .filter(|s| s.1 == scenario)
                .map(|s| s.0)
                .collect();
            if events.is_empty() {
                continue;
            }
            for &h in grid.horizons() {
                for &tolerance in grid.tolerances() {
                    let metrics = evaluate(
                        series,
                        &events,
                        scenario,
                        h,
                        split.test,
                        tolerance,
                        Base::Window,
                    );
                    out.matrix.push(StreamRow {
                        corridor,
                        split,
                        scenario,
                        sent_total: sent.len(),
                        h,
                        tolerance,
                        metrics,
                    });
                }
            }
        }
    }
    out
}
