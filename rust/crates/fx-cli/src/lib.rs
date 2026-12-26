//! Сверка Rust-прогона с эталонными CSV из `reports/latest`.

mod compare;
mod parity;
mod reference;

pub use compare::{Cell, FileReport, Value};
pub use parity::{ParityError, ParityReport, parity};
