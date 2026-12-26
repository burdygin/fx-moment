//! Окна walk-forward: расширяющееся обучение, тест по 6 месяцев, зазор 20 дней (ADR-0004).

use std::fmt;
use std::ops::Range;

use fx_domain::{Horizon, MonthId, PubDate, RateSeries};

const TEST_MONTHS: i32 = 6;
/// Зазор между обучением и тестом, дней публикации.
const PURGE_DAYS: usize = Horizon::CALIBRATION.days();
/// Окно короче не создаётся.
const MIN_TEST_DAYS: usize = 60;

/// Отрезок дат, обе границы включительно.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub start: PubDate,
    pub last: PubDate,
}

impl Window {
    /// Позиции дней ряда, попавших в окно.
    pub fn positions(self, series: &RateSeries) -> Range<usize> {
        series.count_before(self.start)
            ..series
                .count_until(self.last)
                .max(series.count_before(self.start))
    }
}

impl fmt::Display for Window {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04}-{:02}…{:04}-{:02}",
            self.start.year(),
            self.start.month(),
            self.last.year(),
            self.last.month()
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SplitId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Split {
    pub id: SplitId,
    /// Последняя дата публикации в обучении.
    pub train_end: PubDate,
    pub test: Window,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum WindowError {
    #[error("первое тестовое окно короче минимальной длины")]
    FirstTooShort,
    #[error("недостаточно истории до тестового окна")]
    NoHistory,
    #[error("дата вне календаря")]
    Calendar,
}

fn first_day(month: MonthId) -> Result<PubDate, WindowError> {
    let year = i16::try_from(month.year()).map_err(|_| WindowError::Calendar)?;
    PubDate::new(year, month.month(), 1).map_err(|_| WindowError::Calendar)
}

/// Тестовые окна подряд от месяца `first_test` до конца оси `dates` (ось окна анализа).
pub fn make_splits(dates: &[PubDate], first_test: MonthId) -> Result<Vec<Split>, WindowError> {
    let Some(&end) = dates.last() else {
        return Err(WindowError::NoHistory);
    };
    let mut splits = Vec::new();
    let mut month = first_test;
    while first_day(month)? <= end {
        let start = first_day(month)?;
        month = month.shift(TEST_MONTHS);
        let last = first_day(month)?
            .previous_day()
            .map_err(|_| WindowError::Calendar)?
            .min(end);
        let position = dates.partition_point(|d| *d < start);
        if dates.partition_point(|d| *d <= last) - position < MIN_TEST_DAYS {
            if splits.is_empty() {
                return Err(WindowError::FirstTooShort);
            }
            continue;
        }
        let train = position
            .checked_sub(PURGE_DAYS + 1)
            .ok_or(WindowError::NoHistory)?;
        splits.push(Split {
            id: SplitId(splits.len()),
            train_end: dates[train],
            test: Window { start, last },
        });
    }
    Ok(splits)
}

/// Окна протокола: обучение с 2018 года, тесты с января 2021-го.
pub fn walk_forward(axis: &[PubDate]) -> Result<Vec<Split>, WindowError> {
    let analysis_start = PubDate::new(2018, 1, 1).map_err(|_| WindowError::Calendar)?;
    let from = axis.partition_point(|d| *d < analysis_start);
    make_splits(&axis[from..], MonthId::new(2021, 1))
}
