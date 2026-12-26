//! Провал к тренду: отклонение от простой средней за `span` дней в нижних процентилях окна.

use fx_domain::{Direction, IndicatorId, Past, PubDate, Scenario, Speed, Strength};

use crate::rolling::pct_rank;
use crate::{Causal, Fields, RollingMean, RollingWindow, Rule, Scalar};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dip {
    pub span: usize,
    pub window: usize,
    pub pct: f64,
    pub rearm: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Feature {
    pub deviation: f64,
    pub rank: f64,
}

#[derive(Debug)]
pub struct Extractor {
    trend: RollingMean,
    deviations: RollingWindow,
}

impl Causal for Extractor {
    type Out = Feature;

    fn step(&mut self, past: Past<'_>) -> Feature {
        let rate = past.rate().get();
        let deviation = rate / self.trend.push(rate) - 1.0;
        Feature {
            deviation,
            rank: pct_rank(self.deviations.push(deviation)),
        }
    }
}

impl Rule for Dip {
    type Key = (usize, usize);
    type Feature = Feature;
    type Extractor = Extractor;

    const ID: IndicatorId = IndicatorId::DipVsTrend;
    const SCENARIO: Scenario = Scenario::BuyNow;
    const DIRECTION: Direction = Direction::Down;
    const SPEED: Speed = Speed::Medium;

    fn grid() -> Vec<Self> {
        let mut out = Vec::new();
        for span in [20, 40, 80] {
            for window in [120, 250] {
                for pct in [0.05, 0.10, 0.15, 0.20] {
                    for rearm in [3, 5] {
                        out.push(Self {
                            span,
                            window,
                            pct,
                            rearm,
                        });
                    }
                }
            }
        }
        out
    }

    fn key(self) -> (usize, usize) {
        (self.span, self.window)
    }

    fn extractor((span, window): (usize, usize)) -> Extractor {
        Extractor {
            trend: RollingMean::new(span),
            deviations: RollingWindow::new(window),
        }
    }

    fn fires(self, f: &Feature) -> bool {
        f.rank <= self.pct && f.deviation < 0.0
    }

    fn strength(self, f: &Feature) -> Option<Strength> {
        Strength::clipped(1.0 - f.rank / self.pct)
    }

    fn rearm(self) -> usize {
        self.rearm
    }

    fn warmup(self, _: &[PubDate]) -> usize {
        self.span + self.window - 2
    }

    fn params(self) -> Fields {
        vec![
            ("span", Scalar::Int(self.span as i64)),
            ("window", Scalar::Int(self.window as i64)),
            ("pct", Scalar::Float(self.pct)),
            ("rearm", Scalar::Int(self.rearm as i64)),
        ]
    }

    fn facts(self, f: &Feature) -> Fields {
        vec![
            ("dev_pct", Scalar::Float(f.deviation * 100.0)),
            ("pct_rank", Scalar::Float(f.rank)),
            ("window", Scalar::Float(self.window as f64)),
            ("span", Scalar::Float(self.span as f64)),
        ]
    }
}
