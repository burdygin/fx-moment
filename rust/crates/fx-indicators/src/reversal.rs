//! Разворот: курс был у минимума окна и оттолкнулся на `rise_bps` — «окно закрывается».

use fx_domain::{Direction, IndicatorId, Past, PubDate, Scenario, Speed, Strength};

use crate::level::argmin;
use crate::{Causal, Fields, RollingWindow, Rule, Scalar};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reversal {
    pub window: usize,
    pub rise_bps: u32,
    pub max_days_since_min: usize,
    pub rearm: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Feature {
    pub rise_bps: f64,
    pub min_rate: f64,
    pub days_since_min: f64,
}

#[derive(Debug)]
pub struct Extractor {
    window: RollingWindow,
}

impl Causal for Extractor {
    type Out = Feature;

    fn step(&mut self, past: Past<'_>) -> Feature {
        let rate = past.rate().get();
        match self.window.push(rate) {
            Some(w) => {
                let at = argmin(w);
                Feature {
                    rise_bps: (rate / w[at] - 1.0) * 1e4,
                    min_rate: w[at],
                    days_since_min: (w.len() - 1 - at) as f64,
                }
            }
            None => Feature {
                rise_bps: f64::NAN,
                min_rate: f64::NAN,
                days_since_min: f64::NAN,
            },
        }
    }
}

impl Rule for Reversal {
    type Key = usize;
    type Feature = Feature;
    type Extractor = Extractor;

    const ID: IndicatorId = IndicatorId::Reversal;
    const SCENARIO: Scenario = Scenario::WindowClosing;
    const DIRECTION: Direction = Direction::Up;
    const SPEED: Speed = Speed::Slow;

    fn grid() -> Vec<Self> {
        let mut out = Vec::new();
        for window in [60, 120] {
            for rise_bps in [20, 30, 50, 80] {
                for max_days_since_min in [5, 10, 20] {
                    for rearm in [3, 5] {
                        out.push(Self {
                            window,
                            rise_bps,
                            max_days_since_min,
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
        f.rise_bps >= f64::from(self.rise_bps)
            && f.days_since_min >= 1.0
            && f.days_since_min <= self.max_days_since_min as f64
    }

    fn strength(self, f: &Feature) -> Option<Strength> {
        Strength::clipped(f.rise_bps / f64::from(2 * self.rise_bps))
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
            ("rise_bps", Scalar::Int(i64::from(self.rise_bps))),
            (
                "max_days_since_min",
                Scalar::Int(self.max_days_since_min as i64),
            ),
            ("rearm", Scalar::Int(self.rearm as i64)),
        ]
    }

    fn facts(self, f: &Feature) -> Fields {
        vec![
            ("rise_pct", Scalar::Float(f.rise_bps / 100.0)),
            ("min_rate", Scalar::Float(f.min_rate)),
            ("days_since_min", Scalar::Float(f.days_since_min)),
            ("window", Scalar::Float(self.window as f64)),
        ]
    }
}
