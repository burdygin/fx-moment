//! Скользящие статистики. Суммы и дисперсия повторяют арифметику pandas (компенсированное
//! обновление «убрать ушедшее, добавить новое»), чтобы сравнения с порогом совпадали до бита.

use std::collections::VecDeque;

/// Последние `len` значений; отвечает только на полном окне без пропусков.
#[derive(Debug, Clone)]
pub struct RollingWindow {
    len: usize,
    values: VecDeque<f64>,
    missing: usize,
}

impl RollingWindow {
    pub fn new(len: usize) -> Self {
        Self {
            len: len.max(1),
            values: VecDeque::new(),
            missing: 0,
        }
    }

    /// Добавить значение (`NaN` — пропуск) и получить окно, если оно определено.
    pub fn push(&mut self, value: f64) -> Option<&[f64]> {
        if self.values.len() == self.len && self.values.pop_front().is_some_and(f64::is_nan) {
            self.missing -= 1;
        }
        self.missing += usize::from(value.is_nan());
        self.values.push_back(value);
        (self.values.len() == self.len && self.missing == 0)
            .then(|| &*self.values.make_contiguous())
    }
}

/// Доля значений окна, не превышающих последнее; `NaN` на неопределённом окне.
pub(crate) fn pct_rank(window: Option<&[f64]>) -> f64 {
    match window.and_then(|w| w.last().map(|last| (w, *last))) {
        Some((w, last)) => w.iter().filter(|v| **v <= last).count() as f64 / w.len() as f64,
        None => f64::NAN,
    }
}

#[derive(Debug, Clone, Default)]
struct Compensated {
    sum: f64,
    compensation: f64,
}

impl Compensated {
    fn add(sum: &mut f64, compensation: &mut f64, value: f64) {
        let y = value - *compensation;
        let t = *sum + y;
        *compensation = t - *sum - y;
        *sum = t;
    }
}

#[derive(Debug, Clone, Default)]
struct Repeats {
    previous: f64,
    count: usize,
}

impl Repeats {
    fn see(&mut self, value: f64) {
        if value == self.previous {
            self.count += 1;
        } else {
            self.count = 1;
        }
        self.previous = value;
    }
}

/// `rate.rolling(len).mean()`.
#[derive(Debug, Clone)]
pub struct RollingMean {
    len: usize,
    values: VecDeque<f64>,
    total: Compensated,
    removed: f64,
    observed: usize,
    negative: usize,
    repeats: Repeats,
}

impl RollingMean {
    pub fn new(len: usize) -> Self {
        Self {
            len: len.max(1),
            values: VecDeque::new(),
            total: Compensated::default(),
            removed: 0.0,
            observed: 0,
            negative: 0,
            repeats: Repeats::default(),
        }
    }

    pub fn push(&mut self, value: f64) -> f64 {
        if self.values.len() == self.len
            && let Some(old) = self.values.pop_front()
            && !old.is_nan()
        {
            self.observed -= 1;
            Compensated::add(&mut self.total.sum, &mut self.removed, -old);
            self.negative -= usize::from(old.is_sign_negative());
        }
        if self.values.is_empty() {
            self.repeats.previous = value;
            self.repeats.count = 0;
        }
        self.values.push_back(value);
        if !value.is_nan() {
            self.observed += 1;
            Compensated::add(&mut self.total.sum, &mut self.total.compensation, value);
            self.negative += usize::from(value.is_sign_negative());
            self.repeats.see(value);
        }
        if self.observed < self.len {
            return f64::NAN;
        }
        let mean = self.total.sum / self.observed as f64;
        if self.repeats.count >= self.observed {
            self.repeats.previous
        } else if (self.negative == 0 && mean < 0.0)
            || (self.negative == self.observed && mean > 0.0)
        {
            0.0
        } else {
            mean
        }
    }
}

/// `values.rolling(len).std()` (ddof = 1).
#[derive(Debug, Clone)]
pub struct RollingStd {
    len: usize,
    values: VecDeque<f64>,
    observed: usize,
    mean: f64,
    squares: f64,
    added: f64,
    removed: f64,
    repeats: Repeats,
}

impl RollingStd {
    pub fn new(len: usize) -> Self {
        Self {
            len: len.max(2),
            values: VecDeque::new(),
            observed: 0,
            mean: 0.0,
            squares: 0.0,
            added: 0.0,
            removed: 0.0,
            repeats: Repeats::default(),
        }
    }

    pub fn push(&mut self, value: f64) -> f64 {
        if self.values.len() == self.len
            && let Some(old) = self.values.pop_front()
            && !old.is_nan()
        {
            self.remove(old);
        }
        if self.values.is_empty() {
            self.repeats.previous = value;
            self.repeats.count = 0;
        }
        self.values.push_back(value);
        if !value.is_nan() {
            self.add(value);
        }
        if self.observed < self.len {
            f64::NAN
        } else if self.repeats.count >= self.observed {
            0.0
        } else {
            let variance = self.squares / (self.observed - 1) as f64;
            if variance < 0.0 { 0.0 } else { variance.sqrt() }
        }
    }

    fn add(&mut self, value: f64) {
        self.observed += 1;
        self.repeats.see(value);
        let previous_mean = self.mean - self.added;
        let y = value - self.added;
        let t = y - self.mean;
        self.added = t + self.mean - y;
        self.mean += t / self.observed as f64;
        self.squares += (value - previous_mean) * (value - self.mean);
    }

    fn remove(&mut self, value: f64) {
        self.observed -= 1;
        if self.observed == 0 {
            self.mean = 0.0;
            self.squares = 0.0;
            return;
        }
        let previous_mean = self.mean - self.removed;
        let y = value - self.removed;
        let t = y - self.mean;
        self.removed = t + self.mean - y;
        self.mean -= t / self.observed as f64;
        self.squares -= (value - previous_mean) * (value - self.mean);
    }
}
