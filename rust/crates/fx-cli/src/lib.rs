//! Команды `fxm`: сверка с эталоном Python и прогон случайных историй.

mod compare;
mod null;
mod parity;
mod reference;
mod specs;

pub use compare::{Cell, FileReport, Value};
pub use null::{HEADER, Job, NullError, csv_line, run_jobs};
pub use parity::{ParityError, ParityReport, parity};
pub use specs::{SpecsError, parse_specs};
