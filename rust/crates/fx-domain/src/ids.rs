use std::fmt;

/// Имя из внешних данных не входит в закрытый перечень.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("неизвестное имя {name:?} для {kind}")]
pub struct UnknownName {
    pub kind: &'static str,
    pub name: String,
}

macro_rules! named {
    ($(#[$doc:meta])* $ty:ident, $kind:literal, { $($variant:ident = $name:literal),+ $(,)? }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $ty {
            $($variant),+
        }

        impl $ty {
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $name),+
                }
            }
        }

        impl std::str::FromStr for $ty {
            type Err = UnknownName;

            fn from_str(text: &str) -> Result<Self, UnknownName> {
                match text {
                    $($name => Ok(Self::$variant),)+
                    _ => Err(UnknownName { kind: $kind, name: text.to_owned() }),
                }
            }
        }

        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.pad(self.as_str())
            }
        }
    };
}

named!(
    /// Все валюты снимка: коридоры и контекст.
    Currency, "валюты",
    { Tjs = "TJS", Uzs = "UZS", Kgs = "KGS", Amd = "AMD", Kzt = "KZT",
      Usd = "USD", Eur = "EUR", Cny = "CNY" }
);

named!(
    /// Коридор — валюта получателя. Порядок вариантов — порядок прогона.
    Corridor, "коридора",
    { Tjs = "TJS", Uzs = "UZS", Kgs = "KGS", Amd = "AMD", Kzt = "KZT" }
);

impl Corridor {
    pub const fn currency(self) -> Currency {
        match self {
            Self::Tjs => Currency::Tjs,
            Self::Uzs => Currency::Uzs,
            Self::Kgs => Currency::Kgs,
            Self::Amd => Currency::Amd,
            Self::Kzt => Currency::Kzt,
        }
    }
}

named!(
    /// Сценарий пуша.
    Scenario, "сценария",
    { BuyNow = "BUY_NOW", WindowClosing = "WINDOW_CLOSING" }
);

named!(
    /// Класс скорости индикатора (ADR-0005).
    Speed, "скорости",
    { Fast = "fast", Medium = "medium", Slow = "slow" }
);

named!(
    /// Направление курса, при котором индикатор срабатывает.
    Direction, "направления",
    { Down = "down", Up = "up" }
);

named!(
    IndicatorId, "индикатора",
    { Momentum = "momentum", Level = "level", Reversal = "reversal",
      Seasonality = "seasonality", DipVsTrend = "dip_vs_trend", MlLocalMin = "ml_localmin" }
);
