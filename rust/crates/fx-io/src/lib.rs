//! Чтение CSV. Внешние строки проверяются здесь один раз и дальше ходят типами `fx-domain`.

mod cbr;
mod table;

pub use cbr::{read_cbr_csv, read_cbr_panel};
pub use table::{IoError, Row, Table};
