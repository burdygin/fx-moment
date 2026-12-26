//! Таблица стенда: по коридору — даты ряда, признаки и разметка обучения.

use fx_domain::{Corridor, Currency, Horizon, Panel, PubDate, RateSeries, Scenario, Tolerance};
use fx_eval::labels::{self, Reading};
use fx_indicators::features::{Context, Extractor, WIDTH};

use crate::Target;

/// Доля «хороших» дней верхнего терцля выгоды и окно, по которому берётся порог.
const TOP_QUANTILE: f64 = 0.67;
const TOP_WINDOW: usize = 500;
const TOP_MIN: usize = 200;
/// Допуск локального минимума, б. п.
const LOCAL_MIN_BPS: f64 = 10.0;

#[derive(Debug)]
pub(crate) struct Block {
    pub corridor: Corridor,
    pub series: RateSeries,
    pub features: Vec<[f64; WIDTH]>,
}

impl Block {
    /// Признаки дней до позиции `len`; дальше стенду они не нужны.
    pub(crate) fn new(corridor: Corridor, panel: &Panel, len_until: PubDate) -> Self {
        let series = panel.series(corridor.currency()).clone();
        let at = |currency: Currency, date: PubDate| {
            let other = panel.series(currency);
            other
                .position(date)
                .map_or(f64::NAN, |i| other.rates()[i].get())
        };
        let mut extractor = Extractor::default();
        let features = series
            .history(series.count_until(len_until))
            .map(|past| {
                let date = past.today();
                let context = Context {
                    usd: at(Currency::Usd, date),
                    eur: at(Currency::Eur, date),
                    cny: at(Currency::Cny, date),
                };
                extractor.step(past, context)
            })
            .collect();
        Self {
            corridor,
            series,
            features,
        }
    }

    /// Разметка каждого дня признаков; `None` — исход неизвестен.
    pub(crate) fn labels(&self, target: Target) -> Vec<Option<bool>> {
        let rates = self.series.rates();
        let len = self.features.len();
        let hit = |h, reading| {
            (0..len)
                .map(|i| labels::hit(rates, i, Scenario::BuyNow, h, Tolerance::PRIMARY, reading))
                .collect()
        };
        let benefit = |i| labels::benefit_forward(rates, i, Horizon::H20).map(|b| b.get());
        match target {
            Target::HitMean20 => hit(Horizon::H20, Reading::Mean),
            Target::HitMean10 => hit(Horizon::H10, Reading::Mean),
            Target::HitMin20 => hit(Horizon::H20, Reading::Min),
            Target::LocalMin20 => (0..len)
                .map(|i| {
                    let days = Horizon::H20.days();
                    let around = rates.get(i.checked_sub(days)?..=i + days)?;
                    let low = around
                        .iter()
                        .enumerate()
                        .filter(|(k, _)| *k != days)
                        .fold(f64::INFINITY, |acc, (_, r)| acc.min(r.get()));
                    Some(rates[i].get() <= low * (1.0 + LOCAL_MIN_BPS / 1e4))
                })
                .collect(),
            Target::BenefitPositive => (0..len).map(|i| benefit(i).map(|b| b > 0.0)).collect(),
            Target::BenefitTop => {
                let all: Vec<Option<f64>> = (0..len).map(benefit).collect();
                (0..len)
                    .map(|i| {
                        let mut window: Vec<f64> = all[i.saturating_sub(TOP_WINDOW - 1)..=i]
                            .iter()
                            .flatten()
                            .copied()
                            .collect();
                        if window.len() < TOP_MIN {
                            return None;
                        }
                        window.sort_by(f64::total_cmp);
                        let position = TOP_QUANTILE * (window.len() - 1) as f64;
                        let low = position.floor() as usize;
                        let high = position.ceil() as usize;
                        let threshold =
                            window[low] + (window[high] - window[low]) * (position - low as f64);
                        all[i].map(|b| b >= threshold)
                    })
                    .collect()
            }
        }
    }
}
