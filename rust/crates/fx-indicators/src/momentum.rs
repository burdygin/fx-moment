//! Моментум: курс получателя снижается n дней публикации подряд.

use fx_domain::{Direction, IndicatorId, Past, PubDate, Scenario, Speed, Strength};

use crate::{Causal, Fields, Rule, Scalar};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Momentum {
    pub n: usize,
    pub rearm: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Feature {
    /// Длина серии снижений, кончающейся сегодня.
    pub streak: usize,
    /// Изменение за серию, %.
    pub drop_pct: f64,
}

#[derive(Debug, Default)]
pub struct Extractor {
    streak: usize,
}

impl Causal for Extractor {
    type Out = Feature;

    fn step(&mut self, past: Past<'_>) -> Feature {
        let today = past.rate().get();
        let down = past.back(1).is_some_and(|y| today < y.get());
        self.streak = if down { self.streak + 1 } else { 0 };
        let drop_pct = match past.back(self.streak) {
            Some(start) if self.streak > 0 => (today / start.get() - 1.0) * 100.0,
            _ => f64::NAN,
        };
        Feature {
            streak: self.streak,
            drop_pct,
        }
    }
}

impl Rule for Momentum {
    type Key = ();
    type Feature = Feature;
    type Extractor = Extractor;

    const ID: IndicatorId = IndicatorId::Momentum;
    const SCENARIO: Scenario = Scenario::BuyNow;
    const DIRECTION: Direction = Direction::Down;
    const SPEED: Speed = Speed::Fast;

    fn grid() -> Vec<Self> {
        [2, 3, 4, 5, 6]
            .iter()
            .flat_map(|&n| [2, 3].map(|rearm| Self { n, rearm }))
            .collect()
    }

    fn key(self) {}

    fn extractor((): ()) -> Extractor {
        Extractor::default()
    }

    fn fires(self, f: &Feature) -> bool {
        f.streak >= self.n
    }

    fn strength(self, f: &Feature) -> Option<Strength> {
        Strength::clipped(f.streak as f64 / (2 * self.n) as f64)
    }

    fn rearm(self) -> usize {
        self.rearm
    }

    fn warmup(self, _: &[PubDate]) -> usize {
        self.n
    }

    fn params(self) -> Fields {
        vec![
            ("n", Scalar::Int(self.n as i64)),
            ("rearm", Scalar::Int(self.rearm as i64)),
        ]
    }

    fn facts(self, f: &Feature) -> Fields {
        vec![
            ("streak", Scalar::Float(f.streak as f64)),
            ("drop_pct", Scalar::Float(f.drop_pct)),
        ]
    }
}
