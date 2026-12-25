//! Шторм (ADR-0006 п. 8): реализованная волатильность в верхней части своего скользящего года.

use fx_domain::Past;

use crate::rolling::pct_rank;
use crate::{Causal, RollingStd, RollingWindow};

const VOL_WINDOW: usize = 20;
const RANK_WINDOW: usize = 250;
const RANK: f64 = 0.95;

#[derive(Debug)]
pub struct Extractor {
    volatility: RollingStd,
    year: RollingWindow,
}

impl Default for Extractor {
    fn default() -> Self {
        Self {
            volatility: RollingStd::new(VOL_WINDOW),
            year: RollingWindow::new(RANK_WINDOW),
        }
    }
}

impl Causal for Extractor {
    type Out = bool;

    fn step(&mut self, past: Past<'_>) -> bool {
        let change = past
            .back(1)
            .map_or(f64::NAN, |y| past.rate().get().ln() - y.get().ln());
        let volatility = self.volatility.push(change);
        pct_rank(self.year.push(volatility)) > RANK
    }
}
