//! Приоритет индикаторов по исходам прошлых окон, усечённым их концом.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use fx_backtest::MatrixRow;
use fx_domain::{Bps, Corridor, IndicatorId};
use fx_eval::{SplitId, Trunc, stats};

/// Порядок без истории.
pub const DEFAULT_ORDER: [IndicatorId; 6] = [
    IndicatorId::Level,
    IndicatorId::DipVsTrend,
    IndicatorId::MlLocalMin,
    IndicatorId::Seasonality,
    IndicatorId::Reversal,
    IndicatorId::Momentum,
];
/// С такого числа событий индикатор можно отключить.
const MIN_EVENTS: usize = 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ranking {
    /// От самого надёжного.
    pub order: Vec<IndicatorId>,
    /// Только наблюдение: пуша не дают.
    pub muted: Vec<IndicatorId>,
}

impl Ranking {
    pub fn position(&self, indicator: IndicatorId) -> usize {
        self.order
            .iter()
            .position(|i| *i == indicator)
            .unwrap_or(self.order.len())
    }
}

fn default_position(indicator: IndicatorId) -> usize {
    DEFAULT_ORDER
        .iter()
        .position(|i| *i == indicator)
        .unwrap_or(DEFAULT_ORDER.len())
}

/// Ранг для окна `before` по окнам раньше него.
pub fn rank_from_history(matrix: &[MatrixRow], corridor: Corridor, before: SplitId) -> Ranking {
    let mut history: BTreeMap<&str, (IndicatorId, Vec<Trunc>)> = BTreeMap::new();
    for row in matrix {
        if row.corridor == corridor
            && row.split.id < before
            && let Some(t) = row.trunc
            && t.hit_mean.is_some()
            && t.base_mean.is_some()
        {
            history
                .entry(row.indicator.as_str())
                .or_insert_with(|| (row.indicator, Vec::new()))
                .1
                .push(t);
        }
    }
    let mut scored: Vec<(IndicatorId, Option<f64>)> = Vec::new();
    let mut muted = Vec::new();
    for (indicator, rows) in history.into_values() {
        let pooled = |value: fn(&Trunc) -> Option<f64>| {
            stats::weighted(rows.iter().map(|t| (value(t), t.n_scored as f64)))
        };
        let events: usize = rows.iter().map(|t| t.n_scored).sum();
        let lift = match (pooled(|t| t.hit_mean), pooled(|t| t.base_mean)) {
            (Some(hit), Some(base)) if base != 0.0 => Some(hit / base),
            _ => None,
        };
        let excess = pooled(|t| t.benefit_excess.map(Bps::get));
        if events >= MIN_EVENTS && lift.is_some_and(|l| l < 1.0 || !excess.is_some_and(|e| e > 0.0))
        {
            muted.push(indicator);
        }
        scored.push((indicator, lift));
    }
    scored.sort_by(|a, b| {
        let key = |l: Option<f64>| l.map_or(1.0, |v| -v);
        key(a.1)
            .partial_cmp(&key(b.1))
            .unwrap_or(Ordering::Equal)
            .then_with(|| default_position(a.0).cmp(&default_position(b.0)))
    });
    let mut order: Vec<IndicatorId> = scored.into_iter().map(|(i, _)| i).collect();
    for indicator in DEFAULT_ORDER {
        if !order.contains(&indicator) {
            order.push(indicator);
        }
    }
    Ranking { order, muted }
}
