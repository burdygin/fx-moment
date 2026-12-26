//! Варианты стенда из JSON: внешние поля проверяются здесь и дальше ходят типом `Spec`.

use std::collections::BTreeSet;

use fx_indicators::features::Group;
use fx_stand::{
    Cadence, ClassWeight, GateRank, HalfLife, LogregSpec, Model, PerWeek, Regularization, Spec,
    SpecError, Target,
};
use serde_json::{Map, Value};

#[derive(Debug, thiserror::Error)]
pub enum SpecsError {
    #[error("разбор JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("ожидался список вариантов")]
    NotList,
    #[error("вариант {name}: {reason}")]
    Spec { name: String, reason: String },
    #[error("под именем {0} два разных варианта")]
    Conflict(String),
}

/// Почему вариант не считается этим стендом.
enum Refusal {
    Unsupported(String),
    Invalid(String),
}

impl From<SpecError> for Refusal {
    fn from(e: SpecError) -> Self {
        Self::Invalid(e.to_string())
    }
}

fn number(map: &Map<String, Value>, key: &str) -> Result<Option<f64>, Refusal> {
    map.get(key)
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_f64()
                .ok_or_else(|| Refusal::Invalid(format!("{key}: не число")))
        })
        .transpose()
}

fn count(map: &Map<String, Value>, key: &str, default: u32) -> Result<u32, Refusal> {
    match map.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| Refusal::Invalid(format!("{key}: не целое"))),
    }
}

fn flag(map: &Map<String, Value>, key: &str) -> Result<bool, Refusal> {
    match map.get(key) {
        None => Ok(false),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| Refusal::Invalid(format!("{key}: не да/нет"))),
    }
}

const KEYS: [&str; 14] = [
    "name",
    "model",
    "extra",
    "target",
    "C",
    "cw",
    "decay",
    "recent_years",
    "drop_shock",
    "target_fpw",
    "gate_rank120",
    "policy",
    // выгрузки Python: на расчёт не влияют
    "dump",
    "dump_events",
];

fn logreg(map: &Map<String, Value>) -> Result<LogregSpec, Refusal> {
    let text = |key: &str| map.get(key).and_then(Value::as_str);
    let mut groups = BTreeSet::new();
    if let Some(extra) = map.get("extra") {
        for item in extra
            .as_array()
            .ok_or_else(|| Refusal::Invalid("extra: не список".into()))?
        {
            groups.insert(match item.as_str() {
                Some("vol") => Group::Vol,
                Some("tech") => Group::Tech,
                Some("usd") => Group::Usd,
                Some("basket") => Group::Basket,
                Some("cal") => Group::Cal,
                _ => return Err(Refusal::Invalid(format!("extra: нет группы {item}"))),
            });
        }
    }
    let target = match text("target") {
        None | Some("hit_mean20") => Target::HitMean20,
        Some("hit_mean10") => Target::HitMean10,
        Some("hit_min20") => Target::HitMin20,
        Some("localmin20") => Target::LocalMin20,
        Some("benefit_pos") => Target::BenefitPositive,
        Some("benefit_top") => Target::BenefitTop,
        Some(other) => return Err(Refusal::Invalid(format!("target: {other}"))),
    };
    let weights = match map.get("cw") {
        None | Some(Value::Null) => ClassWeight::Uniform,
        Some(v) if v.as_str() == Some("balanced") => ClassWeight::Balanced,
        Some(v) => return Err(Refusal::Invalid(format!("cw: {v}"))),
    };
    let recent_years = match count(map, "recent_years", 0)? {
        0 => None,
        years => Some(u8::try_from(years).map_err(|_| Refusal::Invalid("recent_years".into()))?),
    };
    Ok(LogregSpec {
        groups,
        target,
        c: number(map, "C")?.map_or_else(|| Ok(Regularization::default()), Regularization::new)?,
        weights,
        decay: number(map, "decay")?.map(HalfLife::new).transpose()?,
        recent_years,
        drop_shock: flag(map, "drop_shock")?,
    })
}

fn spec(name: &str, map: &Map<String, Value>) -> Result<Spec, Refusal> {
    let model = map.get("model").and_then(Value::as_str);
    if !matches!(model, Some("logreg" | "level_only" | "calendar")) {
        return Err(Refusal::Unsupported(format!(
            "модель {} не перенесена",
            model.unwrap_or("не названа")
        )));
    }
    if let Some(key) = map.keys().find(|k| !KEYS.contains(&k.as_str())) {
        return Err(Refusal::Unsupported(format!("поле {key} не перенесено")));
    }
    let model = match model {
        Some("level_only") => Model::LevelOnly,
        Some("calendar") => Model::Calendar,
        _ => Model::Logreg(logreg(map)?),
    };
    let defaults = Cadence::default();
    let cadence = match map.get("policy") {
        None => defaults,
        Some(Value::Object(p)) => Cadence {
            cooldown: count(p, "cooldown", defaults.cooldown)?,
            cap: count(p, "cap", defaults.cap)?,
            span: count(p, "span", defaults.span)?,
        },
        Some(other) => return Err(Refusal::Invalid(format!("policy: {other}"))),
    };
    Ok(Spec {
        name: name.to_owned(),
        model,
        target_fpw: number(map, "target_fpw")?
            .map_or_else(|| Ok(PerWeek::default()), PerWeek::new)?,
        gate: number(map, "gate_rank120")?
            .map(GateRank::new)
            .transpose()?,
        cadence,
    })
}

/// Добавить варианты из текста файла. Повтор того же варианта пропускается. Неперенесённые
/// (деревья, поля `harness2`) — отказ, а с `skipped` — запись в этот список.
pub fn parse_specs(
    text: &str,
    out: &mut Vec<Spec>,
    mut skipped: Option<&mut Vec<String>>,
) -> Result<(), SpecsError> {
    let Value::Array(items) = serde_json::from_str(text)? else {
        return Err(SpecsError::NotList);
    };
    for item in &items {
        let map = item.as_object().ok_or(SpecsError::NotList)?;
        let name = map
            .get("name")
            .and_then(Value::as_str)
            .ok_or(SpecsError::NotList)?;
        let refuse = |reason| SpecsError::Spec {
            name: name.to_owned(),
            reason,
        };
        match spec(name, map) {
            Ok(parsed) => match out.iter().find(|s| s.name == parsed.name) {
                None => out.push(parsed),
                Some(same) if *same == parsed => {}
                Some(_) => return Err(SpecsError::Conflict(parsed.name)),
            },
            Err(Refusal::Unsupported(reason)) => match skipped.as_deref_mut() {
                Some(list) => list.push(format!("{name}: {reason}")),
                None => return Err(refuse(reason)),
            },
            Err(Refusal::Invalid(reason)) => return Err(refuse(reason)),
        }
    }
    Ok(())
}
