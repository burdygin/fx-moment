// вспомогательные функции тестов тоже вправе падать на unwrap
#![allow(clippy::unwrap_used)]

use fx_domain::{IndicatorId, Scenario, Strength};
use fx_policy::{Candidate, DEFAULT_ORDER, Decision, PolicyParams, Ranking, Sent, apply};

fn candidate(at: usize, indicator: IndicatorId, scenario: Scenario) -> Candidate {
    Candidate {
        at,
        indicator,
        scenario,
        strength: Strength::new(0.5).unwrap(),
    }
}

fn ranking(muted: &[IndicatorId]) -> Ranking {
    Ranking {
        order: DEFAULT_ORDER.to_vec(),
        muted: muted.to_vec(),
    }
}

#[test]
fn thinning_cooldown_storm_and_mute() {
    use IndicatorId::{Level, Momentum, Reversal};
    let buy = Scenario::BuyNow;
    let day = [
        candidate(0, Level, buy),
        candidate(0, Momentum, buy),
        candidate(2, Level, buy),
        candidate(9, Level, buy),
        candidate(20, Momentum, buy),
        candidate(30, Level, Scenario::WindowClosing),
    ];
    let mut storm = vec![false; 40];
    storm[9] = true;
    let mut history = Vec::new();
    let got = apply(
        &day,
        &ranking(&[Momentum]),
        PolicyParams::default(),
        &mut history,
        &storm,
    );
    assert_eq!(
        got,
        [
            Decision::Sent(buy),
            Decision::Muted,
            Decision::Cooldown,
            Decision::Storm,
            Decision::Muted,
            Decision::Sent(Scenario::WindowClosing),
        ]
    );
    assert_eq!(history.len(), 2);

    // конфликт: после недавнего BUY_NOW идёт WINDOW_CLOSING, без него — BUY_NOW
    let pair = [
        candidate(5, Level, buy),
        candidate(5, Reversal, Scenario::WindowClosing),
    ];
    let run = |mut history: Vec<Sent>| {
        apply(
            &pair,
            &ranking(&[]),
            PolicyParams::default(),
            &mut history,
            &storm,
        )
    };
    assert_eq!(run(vec![]), [Decision::Sent(buy), Decision::Thinned]);
    assert_eq!(
        run(vec![Sent {
            at: 0,
            scenario: buy
        }]),
        [Decision::Thinned, Decision::Sent(Scenario::WindowClosing)]
    );
}
