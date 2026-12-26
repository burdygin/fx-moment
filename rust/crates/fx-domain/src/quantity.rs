#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum QuantityError {
    #[error("курс должен быть конечным положительным числом, получено {0}")]
    Rate(f64),
    #[error("сила сигнала должна лежать в [0, 1], получено {0}")]
    Strength(f64),
    #[error("базисные пункты должны быть конечным числом, получено {0}")]
    Bps(f64),
    #[error("допуск должен быть конечным и неотрицательным, получено {0}")]
    Tolerance(f64),
}

/// Рублей за единицу валюты: конечное положительное число. Ниже — лучше для отправителя.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Rate(f64);

impl Rate {
    pub fn new(value: f64) -> Result<Self, QuantityError> {
        if value.is_finite() && value > 0.0 {
            Ok(Self(value))
        } else {
            Err(QuantityError::Rate(value))
        }
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

/// Сила сигнала 0…1 (ADR-0005).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Strength(f64);

impl Strength {
    pub fn new(value: f64) -> Result<Self, QuantityError> {
        if (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(QuantityError::Strength(value))
        }
    }

    /// Отсечение по [0, 1]; не число — `None`.
    pub fn clipped(value: f64) -> Option<Self> {
        (!value.is_nan()).then(|| Self(value.clamp(0.0, 1.0)))
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

/// Изменение или разница в базисных пунктах.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Bps(f64);

impl Bps {
    pub fn new(value: f64) -> Result<Self, QuantityError> {
        if value.is_finite() {
            Ok(Self(value))
        } else {
            Err(QuantityError::Bps(value))
        }
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

/// Допуск в определении попадания (ADR-0003): неотрицательные базисные пункты.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Tolerance(f64);

impl Tolerance {
    pub const ZERO: Self = Self(0.0);
    /// Рабочий допуск.
    pub const PRIMARY: Self = Self(25.0);
    /// Допуски матрицы.
    pub const MATRIX: [Self; 4] = [Self::ZERO, Self(10.0), Self::PRIMARY, Self(50.0)];

    pub fn new(bps: f64) -> Result<Self, QuantityError> {
        if bps.is_finite() && bps >= 0.0 {
            Ok(Self(bps))
        } else {
            Err(QuantityError::Tolerance(bps))
        }
    }

    pub fn bps(self) -> f64 {
        self.0
    }
}

/// Горизонт в днях публикации (ADR-0002): только перечисленные значения.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Horizon {
    H1,
    H3,
    H5,
    H10,
    H20,
}

impl Horizon {
    pub const ALL: [Self; 5] = [Self::H1, Self::H3, Self::H5, Self::H10, Self::H20];
    /// Горизонт калибровки и сводок (ADR-0004).
    pub const CALIBRATION: Self = Self::H20;

    pub const fn days(self) -> usize {
        match self {
            Self::H1 => 1,
            Self::H3 => 3,
            Self::H5 => 5,
            Self::H10 => 10,
            Self::H20 => 20,
        }
    }
}
