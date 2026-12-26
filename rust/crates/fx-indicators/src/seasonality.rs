//! Сезонность: в конце месяца m−1 — если в прошлые годы курс месяца m обычно был выше, чем m−1.

use std::collections::BTreeSet;

use fx_domain::{Direction, IndicatorId, MonthId, Past, PubDate, Scenario, Speed, Strength};

use crate::{Bounds, Causal, Fields, Rule, Scalar};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seasonality {
    pub min_share: f64,
    pub min_years: u32,
    /// Календарное число, с которого правило смотрит на следующий месяц.
    pub from_day: u8,
    pub rearm: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Feature {
    pub day: u8,
    /// Следующий за сегодняшним календарный месяц.
    pub target_month: u8,
    /// В скольких прошлых годах он был дороже предыдущего.
    pub rose: u32,
    pub years: u32,
}

/// Сумма текущего месяца (по Кахану, как групповая средняя pandas) и счётчики по месяцам года.
#[derive(Debug, Default)]
pub struct Extractor {
    current: Option<MonthId>,
    sum: f64,
    compensation: f64,
    count: u32,
    previous: Option<(MonthId, f64)>,
    rose: [u32; 12],
    years: [u32; 12],
}

impl Extractor {
    fn close_month(&mut self, month: MonthId) {
        let mean = self.sum / f64::from(self.count);
        if let Some((previous, value)) = self.previous
            && previous.shift(1) == month
        {
            let slot = usize::from(month.month() - 1);
            self.years[slot] += 1;
            self.rose[slot] += u32::from(mean > value);
        }
        self.previous = Some((month, mean));
        (self.sum, self.compensation, self.count) = (0.0, 0.0, 0);
    }
}

impl Causal for Extractor {
    type Out = Feature;

    fn step(&mut self, past: Past<'_>) -> Feature {
        let today = past.today();
        let month = today.month_id();
        if let Some(current) = self.current
            && current != month
        {
            self.close_month(current);
        }
        self.current = Some(month);
        let y = past.rate().get() - self.compensation;
        let t = self.sum + y;
        self.compensation = t - self.sum - y;
        self.sum = t;
        self.count += 1;
        let target_month = month.shift(1).month();
        let slot = usize::from(target_month - 1);
        Feature {
            day: today.day(),
            target_month,
            rose: self.rose[slot],
            years: self.years[slot],
        }
    }
}

impl Rule for Seasonality {
    type Key = ();
    type Feature = Feature;
    type Extractor = Extractor;

    const ID: IndicatorId = IndicatorId::Seasonality;
    const SCENARIO: Scenario = Scenario::BuyNow;
    const DIRECTION: Direction = Direction::Down;
    const SPEED: Speed = Speed::Slow;
    const BOUNDS: Bounds = Bounds::SLOW;

    fn grid() -> Vec<Self> {
        let mut out = Vec::new();
        for min_share in [0.5, 0.6, 0.7, 0.8] {
            for min_years in [3, 4] {
                for from_day in [20, 24] {
                    out.push(Self {
                        min_share,
                        min_years,
                        from_day,
                        rearm: 20,
                    });
                }
            }
        }
        out
    }

    fn key(self) {}

    fn extractor((): ()) -> Extractor {
        Extractor::default()
    }

    fn fires(self, f: &Feature) -> bool {
        f.day >= self.from_day
            && f.years >= self.min_years
            && f64::from(f.rose) / f64::from(f.years) >= self.min_share
    }

    fn strength(self, f: &Feature) -> Option<Strength> {
        Strength::clipped(if f.day >= self.from_day && f.years > 0 {
            f64::from(f.rose) / f64::from(f.years)
        } else {
            0.0
        })
    }

    fn rearm(self) -> usize {
        self.rearm
    }

    /// Первый день с `from_day`, когда для следующего месяца набралось `min_years` прошлых пар.
    /// Смотрит только на даты ряда обучения.
    fn warmup(self, calendar: &[PubDate]) -> usize {
        let months: BTreeSet<MonthId> = calendar.iter().map(|d| d.month_id()).collect();
        calendar
            .iter()
            .position(|d| {
                if d.day() < self.from_day {
                    return false;
                }
                let target = d.month_id().shift(1);
                let past = months
                    .iter()
                    .filter(|m| {
                        m.month() == target.month()
                            && m.year() < target.year()
                            && months.contains(&m.shift(-1))
                    })
                    .count();
                past >= self.min_years as usize
            })
            .unwrap_or(calendar.len())
    }

    fn params(self) -> Fields {
        vec![
            ("min_share", Scalar::Float(self.min_share)),
            ("min_years", Scalar::Int(i64::from(self.min_years))),
            ("from_day", Scalar::Int(i64::from(self.from_day))),
            ("rearm", Scalar::Int(self.rearm as i64)),
        ]
    }

    fn facts(self, f: &Feature) -> Fields {
        vec![
            ("k_years", Scalar::Float(f64::from(f.rose))),
            ("n_years", Scalar::Float(f64::from(f.years))),
            ("target_month", Scalar::Float(f64::from(f.target_month))),
        ]
    }
}
