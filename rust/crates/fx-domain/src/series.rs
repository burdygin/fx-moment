use std::collections::BTreeMap;

use crate::{Currency, PubDate, Rate};

/// Ряд курсов по дням публикации: даты строго возрастают, курсы проверены.
#[derive(Debug, Clone, PartialEq)]
pub struct RateSeries {
    dates: Vec<PubDate>,
    rates: Vec<Rate>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PanelError {
    #[error("повтор записи: {currency} на {date}")]
    Duplicate { currency: Currency, date: PubDate },
    #[error("даты ряда не возрастают строго: {0}")]
    Unordered(PubDate),
    #[error("в снимке нет ни одной записи по {0}")]
    MissingCurrency(Currency),
    #[error("столбец {0} длиннее оси дат")]
    Longer(Currency),
}

impl RateSeries {
    pub fn new(points: impl IntoIterator<Item = (PubDate, Rate)>) -> Result<Self, PanelError> {
        let mut series = Self {
            dates: Vec::new(),
            rates: Vec::new(),
        };
        for (date, rate) in points {
            if series.dates.last().is_some_and(|last| *last >= date) {
                return Err(PanelError::Unordered(date));
            }
            series.dates.push(date);
            series.rates.push(rate);
        }
        Ok(series)
    }

    pub fn len(&self) -> usize {
        self.dates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dates.is_empty()
    }

    pub fn dates(&self) -> &[PubDate] {
        &self.dates
    }

    pub fn rates(&self) -> &[Rate] {
        &self.rates
    }

    pub fn last_date(&self) -> Option<PubDate> {
        self.dates.last().copied()
    }

    /// Позиция даты, если в этот день была публикация.
    pub fn position(&self, date: PubDate) -> Option<usize> {
        self.dates.binary_search(&date).ok()
    }

    /// Число дней публикации строго раньше `date`.
    pub fn count_before(&self, date: PubDate) -> usize {
        self.dates.partition_point(|d| *d < date)
    }

    /// Число дней публикации не позже `date`.
    pub fn count_until(&self, date: PubDate) -> usize {
        self.dates.partition_point(|d| *d <= date)
    }

    /// Всё, что известно на день с позицией `index` включительно.
    pub fn past(&self, index: usize) -> Option<Past<'_>> {
        Some(Past {
            dates: self.dates.get(..=index)?,
            rates: self.rates.get(..=index)?,
        })
    }

    /// Растущие «прошлые» по очереди: первые `len` дней ряда.
    pub fn history(&self, len: usize) -> impl Iterator<Item = Past<'_>> {
        (0..len.min(self.len())).filter_map(|i| self.past(i))
    }

    /// Копия первых `len` дней — ряд, каким он был на ту дату.
    pub fn truncated(&self, len: usize) -> Self {
        let len = len.min(self.len());
        Self {
            dates: self.dates[..len].to_vec(),
            rates: self.rates[..len].to_vec(),
        }
    }
}

/// Прошлое ряда на дату T: непустой срез, кончающийся днём T. Дальше T в нём ничего нет, а
/// построить его можно только из [`RateSeries`] — индикатор, получивший `Past`, будущего не видит.
#[derive(Debug, Clone, Copy)]
pub struct Past<'a> {
    dates: &'a [PubDate],
    rates: &'a [Rate],
}

impl<'a> Past<'a> {
    /// Позиция дня T в ряду.
    pub fn index(self) -> usize {
        self.dates.len() - 1
    }

    pub fn today(self) -> PubDate {
        self.dates[self.index()]
    }

    /// Курс действия a_T.
    pub fn rate(self) -> Rate {
        self.rates[self.index()]
    }

    pub fn dates(self) -> &'a [PubDate] {
        self.dates
    }

    pub fn rates(self) -> &'a [Rate] {
        self.rates
    }

    /// Курс `back` дней публикации назад.
    pub fn back(self, back: usize) -> Option<Rate> {
        self.index().checked_sub(back).map(|i| self.rates[i])
    }

    /// Последние `len` курсов, включая сегодняшний; `None`, пока столько не набралось.
    pub fn window(self, len: usize) -> Option<&'a [Rate]> {
        self.rates.len().checked_sub(len).map(|i| &self.rates[i..])
    }
}

/// Общая ось публикации всех валют с переносом последнего курса (`data/calendar.py`).
#[derive(Debug, Clone)]
pub struct Panel {
    dates: Vec<PubDate>,
    columns: BTreeMap<Currency, RateSeries>,
}

#[derive(Debug, Default)]
pub struct PanelBuilder {
    rows: BTreeMap<PubDate, BTreeMap<Currency, Rate>>,
}

impl PanelBuilder {
    pub fn push(
        &mut self,
        currency: Currency,
        date: PubDate,
        rate: Rate,
    ) -> Result<(), PanelError> {
        match self.rows.entry(date).or_default().insert(currency, rate) {
            None => Ok(()),
            Some(_) => Err(PanelError::Duplicate { currency, date }),
        }
    }

    pub fn build(self) -> Result<Panel, PanelError> {
        let dates: Vec<PubDate> = self.rows.keys().copied().collect();
        let mut columns = BTreeMap::new();
        for &currency in Currency::ALL {
            let mut last = None;
            let points = self.rows.iter().filter_map(|(date, row)| {
                last = row.get(&currency).copied().or(last);
                last.map(|rate| (*date, rate))
            });
            let series = RateSeries::new(points)?;
            if series.is_empty() {
                return Err(PanelError::MissingCurrency(currency));
            }
            columns.insert(currency, series);
        }
        Ok(Panel { dates, columns })
    }
}

impl Panel {
    /// Панель по готовым столбцам на общей оси. Столбец короче оси начинается позже неё
    /// (значения прижаты к концу); нужны все валюты.
    pub fn from_columns(
        dates: Vec<PubDate>,
        values: Vec<(Currency, Vec<Rate>)>,
    ) -> Result<Self, PanelError> {
        let mut columns = BTreeMap::new();
        for (currency, rates) in values {
            let start = dates
                .len()
                .checked_sub(rates.len())
                .ok_or(PanelError::Longer(currency))?;
            let series = RateSeries::new(dates[start..].iter().copied().zip(rates))?;
            columns.insert(currency, series);
        }
        for &currency in Currency::ALL {
            if columns.get(&currency).is_none_or(RateSeries::is_empty) {
                return Err(PanelError::MissingCurrency(currency));
            }
        }
        Ok(Self { dates, columns })
    }

    /// Первые `len` дней оси — панель, какой она была на ту дату.
    pub fn truncated(&self, len: usize) -> Self {
        let len = len.min(self.dates.len());
        let last = len.checked_sub(1).map(|i| self.dates[i]);
        Self {
            dates: self.dates[..len].to_vec(),
            columns: self
                .columns
                .iter()
                .map(|(&c, s)| (c, s.truncated(last.map_or(0, |d| s.count_until(d)))))
                .collect(),
        }
    }

    /// Ось публикации: объединение дней по всем валютам.
    pub fn dates(&self) -> &[PubDate] {
        &self.dates
    }

    /// Ряд валюты от её первой записи. `build` гарантирует, что он есть у каждой валюты.
    pub fn series(&self, currency: Currency) -> &RateSeries {
        &self.columns[&currency]
    }
}
