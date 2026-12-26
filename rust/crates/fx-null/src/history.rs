//! Все правила на одной панели и их объединённые числа (`history` и `pooled` из `run.py`).

use fx_backtest::{EngineError, Grid, calendar_matrix, run_corridor};
use fx_domain::{Corridor, IndicatorId, Panel, Scenario};
use fx_eval::{Metrics, WindowError, stats, walk_forward};
use fx_policy::{PolicyParams, evaluate_stream};
use fx_stand::{Spec, SplitRun, Stand, StandError};

/// Индикаторы, считаемые здесь.
const INDICATORS: [IndicatorId; 5] = [
    IndicatorId::DipVsTrend,
    IndicatorId::Level,
    IndicatorId::Momentum,
    IndicatorId::Reversal,
    IndicatorId::Seasonality,
];
/// Поток без обучаемого индикатора: с потоком Python не сравним.
const STREAM: &str = "stream_no_ml";
/// Календарные правила «один сигнал в месяц».
const CALENDAR: [&str; 2] = ["day20-25", "day25"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HistoryError {
    #[error(transparent)]
    Window(#[from] WindowError),
    #[error(transparent)]
    Engine(#[from] EngineError),
    #[error(transparent)]
    Stand(#[from] StandError),
}

/// Объединённые по коридорам и окнам числа правила; веса — число оценённых событий.
#[derive(Debug, Clone, PartialEq)]
pub struct Pooled {
    pub rule: String,
    pub events: usize,
    pub hit: Option<f64>,
    pub base: Option<f64>,
    pub lift: Option<f64>,
    pub excess_bps: Option<f64>,
    pub fwd_bps: Option<f64>,
}

pub fn pooled<'a>(rule: impl Into<String>, rows: impl IntoIterator<Item = &'a Metrics>) -> Pooled {
    let rows: Vec<&Metrics> = rows.into_iter().filter(|m| m.n_scored > 0).collect();
    let events: usize = rows.iter().map(|m| m.n_scored).sum();
    let total = |value: fn(&Metrics) -> Option<f64>| {
        let terms: Vec<f64> = rows
            .iter()
            .filter_map(|m| value(m).map(|v| v * m.n_scored as f64))
            .collect();
        stats::sum(&terms)
    };
    let per_event =
        |value: fn(&Metrics) -> Option<f64>| (events > 0).then(|| total(value) / events as f64);
    let (hit, base) = (total(|m| m.hit_mean), total(|m| m.base_mean));
    Pooled {
        rule: rule.into(),
        events,
        hit: per_event(|m| m.hit_mean),
        base: per_event(|m| m.base_mean),
        lift: (base != 0.0).then_some(hit / base),
        excess_bps: per_event(|m| m.benefit_excess_bps.map(|b| b.get())),
        fwd_bps: per_event(|m| m.benefit_fwd_bps.map(|b| b.get())),
    }
}

/// По какой части оценок объединены числа.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slice {
    /// Одна валюта по всем полугодиям.
    Corridor(Corridor),
    /// Одно полугодие по всем валютам; номер тестового окна с нуля.
    Window(usize),
}

/// Числа варианта стенда по одной валюте или одному полугодию.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub slice: Slice,
    pub pooled: Pooled,
}

/// Строки всех правил и части вариантов стенда.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct History {
    pub rows: Vec<Pooled>,
    /// По каждому варианту стенда: пять валют, затем все полугодия.
    pub parts: Vec<Part>,
}

/// Части одного варианта. Веса и порядок — как у объединённой строки.
fn parts(rule: &str, rows: &[SplitRun], windows: usize) -> impl Iterator<Item = Part> {
    let slices = Corridor::ALL
        .iter()
        .map(|&c| Slice::Corridor(c))
        .chain((0..windows).map(Slice::Window));
    slices.map(move |slice| {
        let inside = rows.iter().filter(|r| match slice {
            Slice::Corridor(c) => r.corridor == c,
            Slice::Window(id) => r.split.id.0 == id,
        });
        Part {
            slice,
            pooled: pooled(rule, inside.map(|r| &r.metrics)),
        }
    })
}

/// Индикаторы, поток, календарь и варианты стенда на одной панели.
pub fn history(panel: &Panel, specs: &[Spec]) -> Result<History, HistoryError> {
    let splits = walk_forward(panel.dates())?;
    let mut matrix = Vec::new();
    let mut stream = Vec::new();
    let mut calendar = Vec::new();
    for &corridor in Corridor::ALL {
        let series = panel.series(corridor.currency());
        let run = run_corridor(corridor, series, &splits, &[], Grid::Primary)?;
        stream.extend(
            evaluate_stream(
                corridor,
                panel,
                &splits,
                &run.signals,
                &run.matrix,
                PolicyParams::default(),
                Grid::Primary,
            )
            .matrix,
        );
        matrix.extend(run.matrix);
        calendar.extend(calendar_matrix(corridor, series, &splits));
    }

    let mut out: Vec<Pooled> = INDICATORS
        .iter()
        .map(|&id| {
            let rows = matrix.iter().filter(|r| r.indicator == id);
            pooled(id.as_str(), rows.map(|r| &r.metrics))
        })
        .collect();
    let sent = stream.iter().filter(|r| r.scenario == Scenario::BuyNow);
    out.push(pooled(STREAM, sent.map(|r| &r.metrics)));
    for name in CALENDAR {
        let rows = calendar
            .iter()
            .filter(|r| r.rule.name == name && r.rule.mode.as_str() == "first");
        out.push(pooled(format!("calendar:{name}"), rows.map(|r| &r.metrics)));
    }
    let mut sliced = Vec::new();
    if !specs.is_empty() {
        let mut stand = Stand::new(panel, &splits)?;
        for spec in specs {
            let run = stand.run(spec)?;
            let rule = if spec.name.starts_with("stand:") {
                spec.name.clone()
            } else {
                format!("stand:{}", spec.name)
            };
            sliced.extend(parts(&rule, &run.rows, splits.len()));
            out.push(pooled(rule, run.rows.iter().map(|r| &r.metrics)));
        }
    }
    Ok(History {
        rows: out,
        parts: sliced,
    })
}
