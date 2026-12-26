//! Уровень: курс в нижних процентилях скользящего окна, при желании — после остановки падения.

use fx_domain::{Direction, IndicatorId, Past, PubDate, Scenario, Speed, Strength};

use crate::rolling::pct_rank;
use crate::{Causal, Fields, RollingWindow, Rule, Scalar};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Level {
    pub window: usize,
    pub pct: f64,
    /// Сколько дней минимум окна должен простоять; 0 — условие выключено.
    pub stall_days: usize,
    pub rearm: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Feature {
    pub rank: f64,
    /// Дней публикации от минимума окна (первого из равных) до сегодня.
    pub days_since_min: f64,
}

#[derive(Debug)]
pub struct Extractor {
    window: RollingWindow,
}

/// Позиция первого минимума.
pub(crate) fn argmin(values: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v < values[best] {
            best = i;
        }
    }
    best
}

impl Causal for Extractor {
    type Out = Feature;

    fn step(&mut self, past: Past<'_>) -> Feature {
        let window = self.window.push(past.rate().get());
        Feature {
            rank: pct_rank(window),
            days_since_min: window.map_or(f64::NAN, |w| (w.len() - 1 - argmin(w)) as f64),
        }
    }
}

impl Rule for Level {
    type Key = usize;
    type Feature = Feature;
    type Extractor = Extractor;

    const ID: IndicatorId = IndicatorId::Level;
    const SCENARIO: Scenario = Scenario::BuyNow;
    const DIRECTION: Direction = Direction::Down;
    const SPEED: Speed = Speed::Medium;

    fn grid() -> Vec<Self> {
        let mut out = Vec::new();
        for window in [60, 120, 250] {
            for pct in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30] {
                for stall_days in [0, 3] {
                    for rearm in [3, 5] {
                        out.push(Self {
                            window,
                            pct,
                            stall_days,
                            rearm,
                        });
                    }
                }
            }
        }
        out
    }

    fn key(self) -> usize {
        self.window
    }

    fn extractor(window: usize) -> Extractor {
        Extractor {
            window: RollingWindow::new(window),
        }
    }

    fn fires(self, f: &Feature) -> bool {
        f.rank <= self.pct && (self.stall_days == 0 || f.days_since_min >= self.stall_days as f64)
    }

    fn strength(self, f: &Feature) -> Option<Strength> {
        Strength::clipped(1.0 - f.rank / self.pct)
    }

    fn rearm(self) -> usize {
        self.rearm
    }

    fn warmup(self, _: &[PubDate]) -> usize {
        self.window - 1
    }

    fn params(self) -> Fields {
        vec![
            ("window", Scalar::Int(self.window as i64)),
            ("pct", Scalar::Float(self.pct)),
            ("stall_days", Scalar::Int(self.stall_days as i64)),
            ("rearm", Scalar::Int(self.rearm as i64)),
        ]
    }

    fn facts(self, f: &Feature) -> Fields {
        vec![
            ("pct_rank", Scalar::Float(f.rank)),
            ("window", Scalar::Float(self.window as f64)),
            ("days_since_min", Scalar::Float(f.days_since_min)),
        ]
    }
}
