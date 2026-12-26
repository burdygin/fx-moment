//! Случайная история: дневные приросты настоящего ряда берутся наугад (по дню или блоком) со
//! случайным знаком. Все валюты дня переставляются вместе, даты настоящие.

use fx_domain::{Currency, Horizon, Panel, PubDate, Rate};

use crate::Rng;

const BLOCK: usize = 20;
/// Приросты берутся с этой даты, история кончается этой датой (плюс горизонт).
const FIRST_STEP: (i16, u8, u8) = (2018, 1, 1);
const LAST_TEST: (i16, u8, u8) = (2026, 6, 30);

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SyntheticError {
    #[error("дата вне календаря")]
    Calendar,
    #[error("у валюты {0} нет курса с первого дня панели")]
    Gap(Currency),
    #[error("приростов меньше, чем длина блока")]
    TooShort,
    #[error("случайный путь вышел за пределы чисел")]
    Overflow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Day,
    Block,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Day => "day",
            Self::Block => "block",
        }
    }

    fn block(self) -> usize {
        match self {
            Self::Day => 1,
            Self::Block => BLOCK,
        }
    }

    fn stream(self) -> u64 {
        match self {
            Self::Day => 1,
            Self::Block => 2,
        }
    }
}

fn date((y, m, d): (i16, u8, u8)) -> Result<PubDate, SyntheticError> {
    PubDate::new(y, m, d).map_err(|_| SyntheticError::Calendar)
}

/// Настоящий ряд прогона: по последний тестовый день и ещё 20 дней публикации, которые только
/// закрывают горизонт.
pub fn real_panel(full: &Panel) -> Result<Panel, SyntheticError> {
    let last = date(LAST_TEST)?;
    let until = full.dates().partition_point(|d| *d <= last);
    Ok(full.truncated(until + Horizon::CALIBRATION.days()))
}

/// Заготовка для многих историй одной панели.
#[derive(Debug)]
pub struct Sampler {
    dates: Vec<PubDate>,
    /// Логарифм курса первого дня по валютам.
    first: Vec<f64>,
    /// Приросты логарифмов: по дню значения всех валют.
    steps: Vec<Vec<f64>>,
}

impl Sampler {
    pub fn new(real: &Panel) -> Result<Self, SyntheticError> {
        let dates = real.dates().to_vec();
        let mut columns = Vec::with_capacity(Currency::ALL.len());
        for &currency in Currency::ALL {
            let series = real.series(currency);
            if series.len() != dates.len() {
                return Err(SyntheticError::Gap(currency));
            }
            columns.push(
                series
                    .rates()
                    .iter()
                    .map(|r| r.get().ln())
                    .collect::<Vec<_>>(),
            );
        }
        let from = date(FIRST_STEP)?;
        let steps = (1..dates.len())
            .filter(|&i| dates[i] >= from)
            .map(|i| columns.iter().map(|c| c[i] - c[i - 1]).collect())
            .collect::<Vec<Vec<f64>>>();
        if steps.len() < BLOCK {
            return Err(SyntheticError::TooShort);
        }
        let first = columns.iter().map(|c| c[0]).collect();
        Ok(Self {
            dates,
            first,
            steps,
        })
    }

    pub fn sample(&self, kind: Kind, seed: u64) -> Result<Panel, SyntheticError> {
        let mut rng = Rng::new(kind.stream(), seed);
        let size = kind.block();
        let n = self.dates.len() - 1;
        let choices = (self.steps.len() - size + 1) as u64;
        let mut path = self.first.clone();
        let mut columns: Vec<Vec<f64>> = path.iter().map(|&v| vec![v]).collect();
        let mut made = 0;
        while made < n {
            let start = rng.below(choices) as usize;
            let sign = rng.sign();
            for step in &self.steps[start..start + size.min(n - made)] {
                for ((level, column), change) in path.iter_mut().zip(&mut columns).zip(step) {
                    *level += sign * change;
                    column.push(*level);
                }
                made += 1;
            }
        }
        let values = Currency::ALL
            .iter()
            .zip(columns)
            .map(|(&currency, column)| {
                let rates = column
                    .iter()
                    .map(|v| Rate::new(v.exp()).map_err(|_| SyntheticError::Overflow))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((currency, rates))
            })
            .collect::<Result<Vec<_>, SyntheticError>>()?;
        Panel::from_columns(self.dates.clone(), values).map_err(|_| SyntheticError::Overflow)
    }
}
