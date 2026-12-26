use std::path::Path;

use fx_domain::{Currency, Panel, PubDate, Rate};

use crate::{IoError, Table};

/// Готовая панель: первый столбец `date` (ось публикации), дальше по столбцу на валюту.
/// Пустые ячейки допустимы только в начале столбца — валюта ещё не котировалась.
pub fn read_panel_csv(path: &Path) -> Result<Panel, IoError> {
    let table = Table::open(path)?;
    let mut dates = Vec::with_capacity(table.len());
    for row in table.rows() {
        dates.push(row.parse("date", PubDate::parse)?);
    }
    let mut columns = Vec::new();
    for name in table.columns().iter().filter(|c| *c != "date") {
        let currency: Currency = name
            .parse()
            .map_err(|_| IoError::MissingColumn(format!("валюта {name}")))?;
        let mut rates = Vec::with_capacity(table.len());
        for row in table.rows() {
            if row.text(name)?.is_empty() && rates.is_empty() {
                continue;
            }
            rates.push(row.parse(name, |text| {
                let value: f64 = text.parse().map_err(|_| format!("не число: {text:?}"))?;
                Rate::new(value).map_err(|e| e.to_string())
            })?);
        }
        columns.push((currency, rates));
    }
    Ok(Panel::from_columns(dates, columns)?)
}
