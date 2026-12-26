//! Чтение CSV. Внешние строки проверяются здесь один раз и дальше ходят типами `fx-domain`.

mod cbr;
mod panel;
mod table;

pub use cbr::{read_cbr_csv, read_cbr_panel};
pub use panel::read_panel_csv;
pub use table::{IoError, Row, Table, read_text};
