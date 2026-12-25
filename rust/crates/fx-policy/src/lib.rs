//! Политика потока (ADR-0006): ранг по прошлым окнам, конфликт сценариев, охлаждение,
//! прореживание, шторм — и оценка отправленного. Без ввода-вывода.

mod policy;
mod rank;
mod stream;

pub use policy::{Candidate, Decision, PolicyParams, Sent, apply};
pub use rank::{DEFAULT_ORDER, Ranking, rank_from_history};
pub use stream::{ShapeRow, Stream, StreamRow, evaluate_stream};
