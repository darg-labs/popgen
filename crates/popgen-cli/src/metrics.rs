//! Fidelity metrics for the decision-tier routing experiment.
//!
//! Two quantities compare a routed run against the full-LLM reference run on the
//! same seed:
//! - **action-distribution divergence** — Jensen–Shannon divergence between the
//!   categorical distributions over agent activities (behavioral fidelity);
//! - **macro-stat distance** — L1 distance between the condition-system outcome
//!   fractions (employment/depression/etc.).

use std::collections::{BTreeMap, BTreeSet};

/// Canonical activity bucket for an action string (matches the engine's
/// `execute_activity` keywords).
pub fn action_label(action: &str) -> &'static str {
    if action.contains("eat") {
        "eat"
    } else if action.contains("sleep") {
        "sleep"
    } else if action.contains("talk") {
        "talk"
    } else if action.contains("work") {
        "work"
    } else if action.contains("walk") {
        "walk"
    } else if action.contains("help") {
        "help"
    } else if action.contains("cooperate") {
        "cooperate"
    } else if action.contains("defect") {
        "defect"
    } else if action.contains("attend_event") {
        "attend_event"
    } else if action.contains("stay_home") {
        "stay_home"
    } else if action.contains("invest") {
        "invest"
    } else {
        "other"
    }
}

/// Jensen–Shannon divergence (base 2, in [0, 1]) between two count histograms.
/// 0 = identical distributions; 1 = maximally different.
pub fn js_divergence(a: &BTreeMap<&'static str, u64>, b: &BTreeMap<&'static str, u64>) -> f64 {
    let (sa, sb): (u64, u64) = (a.values().sum(), b.values().sum());
    if sa == 0 || sb == 0 {
        return 0.0;
    }
    let mut keys: BTreeSet<&'static str> = BTreeSet::new();
    keys.extend(a.keys().copied());
    keys.extend(b.keys().copied());

    // KL term p*log2(p/q), treating 0*log0 as 0.
    let kl = |p: f64, q: f64| {
        if p > 0.0 && q > 0.0 {
            p * (p / q).log2()
        } else {
            0.0
        }
    };

    let mut div = 0.0;
    for k in keys {
        let p = *a.get(k).unwrap_or(&0) as f64 / sa as f64;
        let q = *b.get(k).unwrap_or(&0) as f64 / sb as f64;
        let m = 0.5 * (p + q);
        div += 0.5 * kl(p, m) + 0.5 * kl(q, m);
    }
    div.clamp(0.0, 1.0)
}

/// L1 distance between two keyed metric vectors.
pub fn l1(a: &BTreeMap<&'static str, f64>, b: &BTreeMap<&'static str, f64>) -> f64 {
    let mut keys: BTreeSet<&'static str> = BTreeSet::new();
    keys.extend(a.keys().copied());
    keys.extend(b.keys().copied());
    keys.into_iter()
        .map(|k| (a.get(k).copied().unwrap_or(0.0) - b.get(k).copied().unwrap_or(0.0)).abs())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn js_identical_is_zero_and_disjoint_is_one() {
        let mut a = BTreeMap::new();
        a.insert("work", 10u64);
        a.insert("talk", 10);
        assert!(js_divergence(&a, &a).abs() < 1e-9);

        let mut b = BTreeMap::new();
        b.insert("sleep", 20u64);
        assert!(
            (js_divergence(&a, &b) - 1.0).abs() < 1e-9,
            "disjoint supports → JS=1"
        );
    }

    #[test]
    fn l1_basic() {
        let mut a = BTreeMap::new();
        a.insert("employed", 0.8);
        let mut b = BTreeMap::new();
        b.insert("employed", 0.5);
        assert!((l1(&a, &b) - 0.3).abs() < 1e-9);
    }
}
