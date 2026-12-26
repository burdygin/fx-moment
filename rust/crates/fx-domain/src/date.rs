use std::fmt;

use jiff::civil::Date;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("не дата вида ГГГГ-ММ-ДД или вне календаря")]
pub struct DateError;

/// Дата публикации курса ЦБ — ось времени проекта (ADR-0002).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PubDate(Date);

/// Календарный месяц как порядковое число: соседние месяцы отличаются на единицу.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonthId(i32);

impl MonthId {
    pub fn new(year: i16, month: u8) -> Self {
        Self(i32::from(year) * 12 + i32::from(month) - 1)
    }

    pub fn year(self) -> i32 {
        self.0.div_euclid(12)
    }

    /// 1…12.
    pub fn month(self) -> u8 {
        self.0.rem_euclid(12) as u8 + 1
    }

    pub fn shift(self, months: i32) -> Self {
        Self(self.0 + months)
    }

    /// Число месяцев от `self` до `other` включительно.
    pub fn span_to(self, other: Self) -> usize {
        usize::try_from(other.0 - self.0 + 1).unwrap_or(0)
    }
}

impl PubDate {
    pub fn new(year: i16, month: u8, day: u8) -> Result<Self, DateError> {
        let month = i8::try_from(month).map_err(|_| DateError)?;
        let day = i8::try_from(day).map_err(|_| DateError)?;
        Date::new(year, month, day).map(Self).map_err(|_| DateError)
    }

    pub fn parse(text: &str) -> Result<Self, DateError> {
        let mut parts = text.split('-');
        let (Some(y), Some(m), Some(d), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(DateError);
        };
        if y.len() != 4 || m.len() != 2 || d.len() != 2 {
            return Err(DateError);
        }
        Self::new(
            y.parse().map_err(|_| DateError)?,
            m.parse().map_err(|_| DateError)?,
            d.parse().map_err(|_| DateError)?,
        )
    }

    /// Курс с датой действия D опубликован в D − 1 (ADR-0002).
    pub fn from_effective(effective: &str) -> Result<Self, DateError> {
        Self::parse(effective)?.previous_day()
    }

    pub fn previous_day(self) -> Result<Self, DateError> {
        self.0.yesterday().map(Self).map_err(|_| DateError)
    }

    pub fn year(self) -> i16 {
        self.0.year()
    }

    pub fn month(self) -> u8 {
        self.0.month().unsigned_abs()
    }

    pub fn day(self) -> u8 {
        self.0.day().unsigned_abs()
    }

    /// День недели: понедельник — 0.
    pub fn weekday(self) -> u8 {
        self.0.weekday().to_monday_zero_offset().unsigned_abs()
    }

    /// Та же дата на `years` лет раньше; 29 февраля в невисокосный год — 28-е.
    pub fn years_earlier(self, years: u8) -> Result<Self, DateError> {
        let year = self.year() - i16::from(years);
        Self::new(year, self.month(), self.day()).or_else(|_| Self::new(year, self.month(), 28))
    }

    pub fn month_id(self) -> MonthId {
        MonthId::new(self.year(), self.month())
    }

    /// Календарных дней от `self` до `later` (отрицательно, если `later` раньше).
    pub fn days_until(self, later: Self) -> i64 {
        i64::from(self.0.until(later.0).map_or(0, |span| span.get_days()))
    }
}

impl fmt::Display for PubDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl fmt::Debug for PubDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
