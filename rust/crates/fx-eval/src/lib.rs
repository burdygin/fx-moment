//! Оценка: разметка по будущим курсам, метрики, окна walk-forward (ADR-0003, ADR-0004).
//!
//! Всё, что читает курсы после дня T, живёт здесь; крейт индикаторов от этого крейта не зависит.

pub mod labels;
mod metrics;
pub mod stats;
mod windows;

pub use metrics::{Base, Metrics, Trunc, evaluate, frequency_per_week};
pub use metrics::{Clumpiness, clumpiness};
pub use windows::{Split, SplitId, Window, WindowError, make_splits, walk_forward};
