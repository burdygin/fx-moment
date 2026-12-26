//! Разметка попаданий и выгоды (ADR-0003). Все функции смотрят в будущее: только для оценки и
//! калибровки. `None` — исход ещё не наступил (или не хватает прошлого).

use fx_domain::{Bps, Horizon, Rate, Scenario, Tolerance};

/// Прочтение «курс остался не хуже h дней».
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reading {
    /// Ни один из h дней не был дешевле допуска (строгое).
    Min,
    /// Средний курс h дней не дешевле допуска (рабочее).
    Mean,
}

fn future(rates: &[Rate], at: usize, days: usize) -> Option<&[Rate]> {
    rates.get(at + 1..at + 1 + days)
}

pub fn future_mean(rates: &[Rate], at: usize, h: Horizon) -> Option<f64> {
    let window = future(rates, at, h.days())?;
    Some(window.iter().fold(0.0, |acc, r| acc + r.get()) / window.len() as f64)
}

pub fn future_at(rates: &[Rate], at: usize, days: usize) -> Option<f64> {
    rates.get(at + days).map(|r| r.get())
}

/// Попадание сценария. Для `WINDOW_CLOSING` прочтения и допуск не действуют: курс через h дней
/// не ниже сегодняшнего.
pub fn hit(
    rates: &[Rate],
    at: usize,
    scenario: Scenario,
    h: Horizon,
    tolerance: Tolerance,
    reading: Reading,
) -> Option<bool> {
    let today = rates.get(at)?.get();
    match scenario {
        Scenario::WindowClosing => future_at(rates, at, h.days()).map(|f| f >= today),
        Scenario::BuyNow => {
            let reference = match reading {
                Reading::Mean => future_mean(rates, at, h),
                Reading::Min => future(rates, at, h.days())
                    .map(|w| w.iter().fold(f64::INFINITY, |acc, r| acc.min(r.get()))),
            };
            reference.map(|r| r >= today * (1.0 - tolerance.bps() / 1e4))
        }
    }
}

/// Выгода вперёд, б. п.: > 0 — клиент выиграл, действуя сейчас.
pub fn benefit_forward(rates: &[Rate], at: usize, h: Horizon) -> Option<Bps> {
    Bps::new((future_mean(rates, at, h)? / rates.get(at)?.get() - 1.0) * 1e4).ok()
}

/// Выгода по определению кейса: среднее прошлых и будущих h курсов.
pub fn benefit_symmetric(rates: &[Rate], at: usize, h: Horizon) -> Option<Bps> {
    let days = h.days();
    let past = rates.get(at.checked_sub(days)?..at)?;
    let next = future(rates, at, days)?;
    // порядок сложения как у Python: прошлые от ближнего к дальнему, потом будущие
    let total = past
        .iter()
        .rev()
        .chain(next)
        .fold(0.0, |acc, r| acc + r.get());
    Bps::new((total / (2 * days) as f64 / rates.get(at)?.get() - 1.0) * 1e4).ok()
}

/// Против «подождать k дней»: > 0 — сейчас было лучше.
pub fn wait_benefit(rates: &[Rate], at: usize, days: usize) -> Option<Bps> {
    Bps::new((future_at(rates, at, days)? / rates.get(at)?.get() - 1.0) * 1e4).ok()
}
