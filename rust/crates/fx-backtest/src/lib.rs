//! Калибровка по сетке на обучении, события и метрики на тестовых окнах (`backtest/engine.py`),
//! календарное правило как база (`baselines.py`). Без ввода-вывода.

mod calendar;
mod calibrate;
mod engine;
mod records;

pub use calendar::{CalendarRow, calendar_matrix};
pub use calibrate::{Calibrated, calibrate};
pub use engine::{CorridorRun, EngineError, Grid, run_corridor};
pub use records::{CalibrationRow, Imported, MatrixRow, Payload, SignalRow};
