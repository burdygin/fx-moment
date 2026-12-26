//! Те же правила на рядах без закономерности (ADR-0014, `experiments/null-calibration/run.py`).
//! Без ввода-вывода.

mod history;
mod rng;
mod synthetic;

pub use history::{History, HistoryError, Part, Pooled, Slice, history, pooled};
pub use rng::Rng;
pub use synthetic::{Kind, Sampler, SyntheticError, real_panel};
