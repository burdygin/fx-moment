//! Решение по событиям дня: только по ним и по уже отправленному.

use fx_domain::{IndicatorId, Scenario, Strength};

use crate::Ranking;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyParams {
    /// Дней публикации тишины после пуша.
    pub cooldown_days: usize,
    /// Не больше стольких пушей за скользящее окно `window_days`.
    pub max_per_window: usize,
    pub window_days: usize,
    /// `BUY_NOW` за столько дней отдаёт приоритет `WINDOW_CLOSING`.
    pub conflict_window: usize,
}

impl Default for PolicyParams {
    fn default() -> Self {
        Self {
            cooldown_days: 3,
            max_per_window: 2,
            window_days: 5,
            conflict_window: 10,
        }
    }
}

/// Событие-кандидат.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Позиция дня в ряду коридора.
    pub at: usize,
    pub indicator: IndicatorId,
    pub scenario: Scenario,
    pub strength: Strength,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Пуш ушёл с этим сценарием.
    Sent(Scenario),
    Muted,
    Thinned,
    Cooldown,
    Storm,
}

impl Decision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sent(_) => "sent",
            Self::Muted => "muted",
            Self::Thinned => "thinned",
            Self::Cooldown => "cooldown",
            Self::Storm => "storm",
        }
    }
}

/// Отправленный пуш — память охлаждения и конфликта.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sent {
    pub at: usize,
    pub scenario: Scenario,
}

/// Решения по кандидатам одного коридора, упорядоченным по дню (внутри дня — по имени
/// индикатора). `history` дополняется отправленным; `storm` — шторм по дням ряда.
pub fn apply(
    candidates: &[Candidate],
    ranking: &Ranking,
    params: PolicyParams,
    history: &mut Vec<Sent>,
    storm: &[bool],
) -> Vec<Decision> {
    let mut out = vec![Decision::Muted; candidates.len()];
    let mut start = 0;
    for day in candidates.chunk_by(|a, b| a.at == b.at) {
        let at = day[0].at;
        let mut live: Vec<usize> = (0..day.len())
            .filter(|&i| !ranking.muted.contains(&day[i].indicator))
            .collect();
        // ранг, затем сила по убыванию; сортировка устойчива
        live.sort_by(|&a, &b| {
            ranking
                .position(day[a].indicator)
                .cmp(&ranking.position(day[b].indicator))
                .then_with(|| day[b].strength.get().total_cmp(&day[a].strength.get()))
        });
        let offset = start;
        start += day.len();
        let Some(&top) = live.first() else {
            continue;
        };
        let has = |s: Scenario| live.iter().copied().find(|&i| day[i].scenario == s);
        let (mut chosen, mut scenario) = (top, day[top].scenario);
        if let (Some(closing), Some(buy)) = (has(Scenario::WindowClosing), has(Scenario::BuyNow)) {
            let recent_buy = history
                .iter()
                .any(|s| s.scenario == Scenario::BuyNow && at - s.at <= params.conflict_window);
            (chosen, scenario) = if recent_buy {
                (closing, Scenario::WindowClosing)
            } else {
                (buy, Scenario::BuyNow)
            };
        }
        for &i in &live {
            out[offset + i] = Decision::Thinned;
        }
        let cooling = history
            .last()
            .is_some_and(|s| at - s.at <= params.cooldown_days);
        let crowded = history
            .iter()
            .filter(|s| at - s.at < params.window_days)
            .count()
            >= params.max_per_window;
        out[offset + chosen] = if storm.get(at).copied().unwrap_or(false) {
            Decision::Storm
        } else if cooling || crowded {
            Decision::Cooldown
        } else {
            history.push(Sent { at, scenario });
            Decision::Sent(scenario)
        };
    }
    out
}
