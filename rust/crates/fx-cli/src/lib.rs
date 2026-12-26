//! Команды `fxm`: сверка с эталонами Python и прогон случайных историй.

mod check;
mod compare;
mod null;
mod parity;
mod reference;
mod specs;

pub use check::{CheckError, CheckReport, SpecCheck, check_null};
pub use compare::{Cell, FileReport, Value};
pub use null::{HEADER, Job, NullError, csv_line, run_jobs};
pub use parity::{ParityError, ParityReport, parity};
pub use specs::{SpecsError, parse_specs};
