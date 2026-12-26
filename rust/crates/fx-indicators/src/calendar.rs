//! Календарное правило без параметров и калибровки (`baselines.py`).

use fx_domain::{MonthId, Past};

use crate::Causal;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Первый день публикации окна в каждом месяце — один пуш в месяц.
    First,
    /// Каждый день окна.
    All,
}

impl Mode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::All => "all",
        }
    }
}

/// Окно чисел месяца и режим.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CalendarRule {
    pub name: &'static str,
    pub from_day: u8,
    pub to_day: u8,
    pub mode: Mode,
}

const fn rule(name: &'static str, from_day: u8, to_day: u8, mode: Mode) -> CalendarRule {
    CalendarRule {
        name,
        from_day,
        to_day,
        mode,
    }
}

/// Правила отчёта. У окна 20–28 режима `first` нет: он совпал бы с 20–25.
pub const CALENDAR_RULES: [CalendarRule; 5] = [
    rule("day20-25", 20, 25, Mode::First),
    rule("day20-25", 20, 25, Mode::All),
    rule("day20-28", 20, 28, Mode::All),
    rule("day25", 25, 31, Mode::First),
    rule("day25", 25, 31, Mode::All),
];

impl CalendarRule {
    pub fn label(self) -> String {
        format!("calendar:{}:{}", self.name, self.mode.as_str())
    }

    pub fn extractor(self) -> Extractor {
        Extractor {
            rule: self,
            seen: None,
        }
    }
}

#[derive(Debug)]
pub struct Extractor {
    rule: CalendarRule,
    /// Месяц, в котором окно уже открывалось.
    seen: Option<MonthId>,
}

impl Causal for Extractor {
    type Out = bool;

    fn step(&mut self, past: Past<'_>) -> bool {
        let today = past.today();
        if !(self.rule.from_day..=self.rule.to_day).contains(&today.day()) {
            return false;
        }
        let first = self.seen.replace(today.month_id()) != Some(today.month_id());
        first || self.rule.mode == Mode::All
    }
}
