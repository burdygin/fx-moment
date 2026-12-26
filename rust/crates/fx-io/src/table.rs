use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum IoError {
    #[error("не открыть {path}: {source}")]
    Open {
        path: String,
        source: std::io::Error,
    },
    #[error("разбор CSV: {0}")]
    Csv(#[from] csv::Error),
    #[error("в CSV нет столбца {0}")]
    MissingColumn(String),
    #[error("повтор столбца {0}")]
    DuplicateColumn(String),
    #[error("строка {line}, столбец {column}: {reason}")]
    Cell {
        line: usize,
        column: String,
        reason: String,
    },
    #[error("снимок курсов: {0}")]
    Panel(#[from] fx_domain::PanelError),
}

/// Текстовый файл целиком.
pub fn read_text(path: &Path) -> Result<String, IoError> {
    std::fs::read_to_string(path).map_err(|source| IoError::Open {
        path: path.display().to_string(),
        source,
    })
}

/// CSV с заголовком, прочитанный целиком.
#[derive(Debug)]
pub struct Table {
    columns: Vec<String>,
    index: HashMap<String, usize>,
    records: Vec<csv::StringRecord>,
}

impl Table {
    pub fn read(reader: impl Read) -> Result<Self, IoError> {
        let mut csv = csv::Reader::from_reader(reader);
        let columns: Vec<String> = csv.headers()?.iter().map(str::to_owned).collect();
        let mut index = HashMap::new();
        for (i, name) in columns.iter().enumerate() {
            if index.insert(name.clone(), i).is_some() {
                return Err(IoError::DuplicateColumn(name.clone()));
            }
        }
        let records = csv.records().collect::<Result<_, _>>()?;
        Ok(Self {
            columns,
            index,
            records,
        })
    }

    pub fn open(path: &Path) -> Result<Self, IoError> {
        let file = std::fs::File::open(path).map_err(|source| IoError::Open {
            path: path.display().to_string(),
            source,
        })?;
        Self::read(file)
    }

    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn rows(&self) -> impl Iterator<Item = Row<'_>> {
        (0..self.records.len()).map(|i| Row { table: self, at: i })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Row<'a> {
    table: &'a Table,
    at: usize,
}

impl<'a> Row<'a> {
    pub fn text(self, column: &str) -> Result<&'a str, IoError> {
        self.table
            .index
            .get(column)
            .and_then(|&i| self.table.records[self.at].get(i))
            .ok_or_else(|| IoError::MissingColumn(column.to_owned()))
    }

    /// Разбор ячейки; отказ называет строку и столбец.
    pub fn parse<T, E: std::fmt::Display>(
        self,
        column: &str,
        parse: impl FnOnce(&str) -> Result<T, E>,
    ) -> Result<T, IoError> {
        parse(self.text(column)?).map_err(|e| IoError::Cell {
            line: self.at + 2,
            column: column.to_owned(),
            reason: e.to_string(),
        })
    }
}
