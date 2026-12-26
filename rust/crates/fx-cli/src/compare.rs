//! Построчная сверка по ключу: целые, даты и строки — точно, числа — с относительным допуском.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use fx_indicators::Scalar;
use fx_io::Table;

use crate::ParityError;

const RELATIVE_TOLERANCE: f64 = 1e-9;
/// Сколько расхождений файла показывать.
const SHOWN: usize = 8;

/// Значение внутри JSON-объекта.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    Scalar(Scalar),
    Bool(bool),
    Null,
}

/// Посчитанная ячейка.
#[derive(Debug, Clone, PartialEq)]
pub enum Cell {
    Int(usize),
    /// `None` — пропуск: в эталоне пустая ячейка.
    Num(Option<f64>),
    Text(String),
    Bool(bool),
    Object(Vec<(&'static str, Value)>),
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= RELATIVE_TOLERANCE * a.abs().max(b.abs())
}

fn same_json(ours: Value, theirs: &serde_json::Value) -> bool {
    use serde_json::Value as Json;
    match (ours, theirs) {
        (Value::Null, Json::Null) => true,
        (Value::Bool(a), Json::Bool(b)) => a == *b,
        (Value::Scalar(Scalar::Int(a)), Json::Number(b)) => b.as_i64() == Some(a),
        (Value::Scalar(Scalar::Float(a)), Json::Number(b)) => {
            b.is_f64() && b.as_f64().is_some_and(|b| close(a, b))
        }
        _ => false,
    }
}

impl Cell {
    fn matches(&self, text: &str) -> bool {
        match self {
            Self::Int(v) => text.parse::<f64>().is_ok_and(|t| t == *v as f64),
            Self::Num(None) => text.is_empty(),
            Self::Num(Some(v)) => text.parse::<f64>().is_ok_and(|t| close(*v, t)),
            Self::Text(v) => v == text,
            Self::Bool(v) => text == if *v { "True" } else { "False" },
            Self::Object(fields) => {
                let Ok(serde_json::Value::Object(theirs)) = serde_json::from_str(text) else {
                    return false;
                };
                theirs.len() == fields.len()
                    && fields
                        .iter()
                        .all(|(name, v)| theirs.get(*name).is_some_and(|t| same_json(*v, t)))
            }
        }
    }
}

/// Строка результата: ячейки по именам столбцов.
pub(crate) type Record = Vec<(&'static str, Cell)>;

#[derive(Debug)]
pub struct FileReport {
    pub file: String,
    pub rows: usize,
    pub columns: usize,
    pub mismatches: usize,
    /// Столбцы бутстреп-интервалов: не сверяются.
    pub skipped_columns: Vec<String>,
    /// Что и почему вне сверки по строкам.
    pub note: String,
    pub examples: Vec<String>,
}

impl fmt::Display for FileReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:<34} строк {:>5}  столбцов {:>2}  расхождений {}",
            self.file, self.rows, self.columns, self.mismatches
        )?;
        if !self.note.is_empty() {
            write!(f, "  [{}]", self.note)?;
        }
        for line in &self.examples {
            write!(f, "\n    {line}")?;
        }
        Ok(())
    }
}

fn skipped(column: &str) -> bool {
    column.ends_with("_ci_lo") || column.ends_with("_ci_hi")
}

/// Сверяет `ours` со строками эталона, прошедшими `scope`. Лишняя или недостающая строка,
/// недостающий или лишний столбец и повтор ключа — расхождения.
pub(crate) fn compare(
    file: &str,
    reference: &Table,
    key: &[&str],
    ours: &[Record],
    scope: impl Fn(fx_io::Row<'_>) -> Result<bool, fx_io::IoError>,
    note: &str,
) -> Result<FileReport, ParityError> {
    let columns: Vec<&str> = reference
        .columns()
        .iter()
        .map(String::as_str)
        .filter(|c| !skipped(c))
        .collect();
    let mut report = FileReport {
        file: file.to_owned(),
        rows: 0,
        columns: columns.len(),
        mismatches: 0,
        skipped_columns: reference
            .columns()
            .iter()
            .filter(|c| skipped(c))
            .cloned()
            .collect(),
        note: note.to_owned(),
        examples: Vec::new(),
    };
    let fail = |report: &mut FileReport, text: String| {
        report.mismatches += 1;
        if report.examples.len() < SHOWN {
            report.examples.push(text);
        }
    };

    // ключ строится из текста эталона; числа ключа приводятся к одной записи
    let canonical = |text: &str| {
        text.parse::<f64>()
            .map_or(text.to_owned(), |v| v.to_string())
    };
    let mut mine: BTreeMap<Vec<String>, BTreeMap<&str, &Cell>> = BTreeMap::new();
    for record in ours {
        let cells: BTreeMap<&str, &Cell> = record.iter().map(|(n, c)| (*n, c)).collect();
        let id: Vec<String> = key
            .iter()
            .map(|k| match cells.get(k) {
                Some(Cell::Int(v)) => v.to_string(),
                Some(Cell::Num(Some(v))) => v.to_string(),
                Some(Cell::Text(v)) => v.clone(),
                _ => String::new(),
            })
            .collect();
        let extra: Vec<&&str> = cells.keys().filter(|c| !columns.contains(c)).collect();
        if !extra.is_empty() {
            fail(&mut report, format!("{id:?}: лишние столбцы {extra:?}"));
        }
        if mine.insert(id.clone(), cells).is_some() {
            fail(&mut report, format!("{id:?}: повтор ключа у нас"));
        }
    }

    let mut seen = BTreeSet::new();
    for row in reference.rows() {
        if !scope(row)? {
            continue;
        }
        report.rows += 1;
        let id = key
            .iter()
            .map(|k| row.text(k).map(canonical))
            .collect::<Result<Vec<_>, _>>()?;
        if !seen.insert(id.clone()) {
            fail(&mut report, format!("{id:?}: повтор ключа в эталоне"));
        }
        let Some(cells) = mine.get(&id) else {
            fail(&mut report, format!("{id:?}: строки нет у нас"));
            continue;
        };
        for &column in &columns {
            let text = row.text(column)?;
            match cells.get(column) {
                Some(cell) if cell.matches(text) => {}
                Some(cell) => fail(
                    &mut report,
                    format!("{id:?} {column}: у нас {cell:?}, эталон {text:?}"),
                ),
                None => fail(&mut report, format!("{id:?}: столбца {column} нет у нас")),
            }
        }
    }
    for id in mine.keys().filter(|id| !seen.contains(*id)) {
        fail(&mut report, format!("{id:?}: строки нет в эталоне"));
    }
    Ok(report)
}
