//! Признаки стенда `logreg-v1` (`base_feats`, `extra_feats`). Вычислитель получает дни по одному и
//! хранит только прошлое, поэтому признак дня T не может зависеть от курсов после T.
//! Значение `NaN` — признак ещё не определён; арифметика скользящих окон повторяет pandas.

use std::collections::VecDeque;

use fx_domain::Past;

use crate::{RollingMean, RollingStd, RollingWindow, pct_rank};

/// Группа признаков; `base` есть всегда.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Group {
    Base,
    Vol,
    Tech,
    Usd,
    Basket,
    Cal,
}

const BASE: usize = 13;
const VOL: usize = 4;
const TECH: usize = 6;
const USD: usize = 8;
const BASKET: usize = 5;
const CAL: usize = 3;

/// Число всех признаков одного дня.
pub const WIDTH: usize = BASE + VOL + TECH + USD + BASKET + CAL;
/// Столбец `rank120` — по нему работают фильтр `gate_rank120` и вариант `level_only`.
pub const RANK120: usize = 0;

impl Group {
    /// Группы в порядке столбцов.
    pub const ALL: [Self; 6] = [
        Self::Base,
        Self::Vol,
        Self::Tech,
        Self::Usd,
        Self::Basket,
        Self::Cal,
    ];

    pub fn columns(self) -> std::ops::Range<usize> {
        let (from, len) = match self {
            Self::Base => (0, BASE),
            Self::Vol => (BASE, VOL),
            Self::Tech => (BASE + VOL, TECH),
            Self::Usd => (BASE + VOL + TECH, USD),
            Self::Basket => (BASE + VOL + TECH + USD, BASKET),
            Self::Cal => (BASE + VOL + TECH + USD + BASKET, CAL),
        };
        from..from + len
    }
}

/// Курсы контекста того же дня, что `Past` коридора; `NaN` — валюта ещё не котировалась.
#[derive(Debug, Clone, Copy)]
pub struct Context {
    pub usd: f64,
    pub eur: f64,
    pub cny: f64,
}

/// Значения `len` последних дней: `back(k)` — k дней назад.
#[derive(Debug)]
struct Lags {
    len: usize,
    values: VecDeque<f64>,
}

impl Lags {
    fn new(len: usize) -> Self {
        Self {
            len: len + 1,
            values: VecDeque::new(),
        }
    }

    fn push(&mut self, value: f64) {
        if self.values.len() == self.len {
            self.values.pop_front();
        }
        self.values.push_back(value);
    }

    fn back(&self, k: usize) -> f64 {
        self.values
            .len()
            .checked_sub(k + 1)
            .map_or(f64::NAN, |i| self.values[i])
    }

    /// `pct_change(k)`.
    fn change(&self, k: usize) -> f64 {
        self.back(0) / self.back(k) - 1.0
    }
}

/// `ewm(span=…).mean()` с `adjust=True`.
#[derive(Debug)]
struct Ewm {
    decay: f64,
    mean: f64,
    weight: f64,
}

impl Ewm {
    fn new(span: f64) -> Self {
        Self {
            decay: 1.0 - 2.0 / (span + 1.0),
            mean: f64::NAN,
            weight: 1.0,
        }
    }

    fn push(&mut self, value: f64) -> f64 {
        if self.mean.is_nan() {
            self.mean = value;
        } else {
            self.weight *= self.decay;
            if self.mean != value {
                self.mean = (self.weight * self.mean + value) / (self.weight + 1.0);
            }
            self.weight += 1.0;
        }
        self.mean
    }
}

fn extreme(window: Option<&[f64]>, pick: fn(f64, f64) -> f64) -> f64 {
    window
        .and_then(|w| w.iter().copied().reduce(pick))
        .unwrap_or(f64::NAN)
}

#[derive(Debug)]
pub struct Extractor {
    rate: Lags,
    usd: Lags,
    eur: Lags,
    cny: Lags,
    local: Lags,
    eurusd: Lags,
    usdcny: Lags,
    mean20: Lags,
    rank60: RollingWindow,
    rank120: RollingWindow,
    rank250: RollingWindow,
    down: u32,
    up: u32,
    ma60: RollingMean,
    min60: RollingWindow,
    max120: RollingWindow,
    vol20: RollingStd,
    vol60: RollingStd,
    abs10: RollingMean,
    abs_rank: RollingWindow,
    gains: RollingMean,
    losses: RollingMean,
    avg20: RollingMean,
    avg60: RollingMean,
    std20: RollingStd,
    std60: RollingStd,
    fast: Ewm,
    slow: Ewm,
    usd_rank: RollingWindow,
    usd_vol: RollingStd,
    local_rank: RollingWindow,
    local_avg: RollingMean,
    local_std: RollingStd,
    eurusd_rank: RollingWindow,
}

impl Default for Extractor {
    fn default() -> Self {
        Self {
            rate: Lags::new(20),
            usd: Lags::new(20),
            eur: Lags::new(5),
            cny: Lags::new(5),
            local: Lags::new(20),
            eurusd: Lags::new(5),
            usdcny: Lags::new(5),
            mean20: Lags::new(5),
            rank60: RollingWindow::new(60),
            rank120: RollingWindow::new(120),
            rank250: RollingWindow::new(250),
            down: 0,
            up: 0,
            ma60: RollingMean::new(60),
            min60: RollingWindow::new(60),
            max120: RollingWindow::new(120),
            vol20: RollingStd::new(20),
            vol60: RollingStd::new(60),
            abs10: RollingMean::new(10),
            abs_rank: RollingWindow::new(120),
            gains: RollingMean::new(14),
            losses: RollingMean::new(14),
            avg20: RollingMean::new(20),
            avg60: RollingMean::new(60),
            std20: RollingStd::new(20),
            std60: RollingStd::new(60),
            fast: Ewm::new(12.0),
            slow: Ewm::new(26.0),
            usd_rank: RollingWindow::new(120),
            usd_vol: RollingStd::new(20),
            local_rank: RollingWindow::new(120),
            local_avg: RollingMean::new(60),
            local_std: RollingStd::new(60),
            eurusd_rank: RollingWindow::new(120),
        }
    }
}

impl Extractor {
    /// Признаки дня T. Дни подают по одному, начиная с первого.
    pub fn step(&mut self, past: Past<'_>, context: Context) -> [f64; WIDTH] {
        let (r, date) = (past.rate().get(), past.today());
        let Context { usd, eur, cny } = context;
        self.rate.push(r);
        self.usd.push(usd);
        self.eur.push(eur);
        self.cny.push(cny);
        self.local.push(r / usd);
        self.eurusd.push(eur / usd);
        self.usdcny.push(usd / cny);

        let change = r - self.rate.back(1);
        self.down = if change < 0.0 { self.down + 1 } else { 0 };
        self.up = if change > 0.0 { self.up + 1 } else { 0 };
        let month = f64::from(date.month());
        let harmonic = |k: f64| 2.0 * std::f64::consts::PI * k * month / 12.0;

        let ret1 = self.rate.change(1);
        let vol20 = self.vol20.push(ret1);
        let vol60 = self.vol60.push(ret1);
        let abs = self.abs10.push(ret1.abs());
        let gain = if change.is_nan() {
            change
        } else {
            change.max(0.0)
        };
        let loss = if change.is_nan() {
            change
        } else {
            -change.min(0.0)
        };
        let (gain, loss) = (self.gains.push(gain), self.losses.push(loss));
        let loss = if loss == 0.0 { f64::NAN } else { loss };
        let avg20 = self.avg20.push(r);
        self.mean20.push(avg20);
        let local = self.local.back(0);
        let day = date.day();

        let values = [
            pct_rank(self.rank120.push(r)),
            pct_rank(self.rank60.push(r)),
            pct_rank(self.rank250.push(r)),
            f64::from(self.down),
            f64::from(self.up),
            self.rate.change(5),
            self.rate.change(20),
            r / self.ma60.push(r) - 1.0,
            r / extreme(self.min60.push(r), f64::min) - 1.0,
            harmonic(1.0).sin(),
            harmonic(1.0).cos(),
            harmonic(2.0).sin(),
            harmonic(2.0).cos(),
            vol20,
            vol60,
            vol20 / vol60,
            pct_rank(self.abs_rank.push(abs)),
            100.0 - 100.0 / (1.0 + gain / loss),
            (r - avg20) / self.std20.push(r),
            (r - self.avg60.push(r)) / self.std60.push(r),
            (self.fast.push(r) - self.slow.push(r)) / r,
            r / extreme(self.max120.push(r), f64::max) - 1.0,
            self.mean20.change(5),
            self.usd.change(5),
            self.usd.change(20),
            pct_rank(self.usd_rank.push(usd)),
            self.usd_vol.push(self.usd.change(1)),
            self.local.change(5),
            self.local.change(20),
            pct_rank(self.local_rank.push(local)),
            (local - self.local_avg.push(local)) / self.local_std.push(local),
            self.eur.change(5),
            self.cny.change(5),
            self.eurusd.change(5),
            pct_rank(self.eurusd_rank.push(self.eurusd.back(0))),
            self.usdcny.change(5),
            f64::from(day),
            f64::from(date.weekday()),
            f64::from(u8::from(day >= 25)),
        ];
        // деление на нулевой разброс не даёт числа — строка выпадает, как прочие пропуски
        values.map(|v| if v.is_finite() { v } else { f64::NAN })
    }
}
