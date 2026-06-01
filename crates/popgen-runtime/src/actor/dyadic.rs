//! Per-agent dyadic interaction memory for the reciprocity / IPD experiment
//! (row-3 of the decision-class taxonomy of [Sarkar 2026, Paper 1]).
//!
//! Each agent keeps a small ring buffer of (partner, my_action, partner_action,
//! tick) entries. These are logged in `process_tick_inner` Pass C whenever the
//! agent is paired with another agent that tick. The LLM tier reads the last
//! few entries with a given partner via the request's `context` extras and can
//! reproduce reciprocity / tit-for-tat dynamics; the heuristic tier is
//! stateless and structurally cannot use this history at all --- that is the
//! information gap row-3 of the criterion tests.

use popgen_core::AgentId;
use std::collections::VecDeque;

/// One historical interaction between two agents.
#[derive(Debug, Clone)]
pub struct DyadicEntry {
    /// The other agent in the interaction.
    pub partner: AgentId,
    /// The action this agent took.
    pub my_action: String,
    /// The action the partner took (in the same tick).
    pub partner_action: String,
    /// Tick at which the interaction was recorded.
    pub tick: u64,
}

/// A bounded ring buffer of dyadic interactions. Lives on `AgentActor`.
#[derive(Debug, Clone)]
pub struct DyadicHistory {
    entries: VecDeque<DyadicEntry>,
    cap: usize,
}

impl Default for DyadicHistory {
    fn default() -> Self {
        Self::new(64)
    }
}

impl DyadicHistory {
    /// New empty history holding the last `cap` interactions across all
    /// partners. The 64 default is small enough to keep prompt sizes bounded
    /// and large enough for typical experiment scales (16 agents × ~60 ticks).
    pub fn new(cap: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(cap),
            cap: cap.max(1),
        }
    }

    /// Record a new interaction, evicting the oldest if capped.
    pub fn push(&mut self, e: DyadicEntry) {
        if self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back(e);
    }

    /// The `n` most-recent interactions with `partner`, newest first.
    pub fn recent_with(&self, partner: AgentId, n: usize) -> Vec<&DyadicEntry> {
        self.entries
            .iter()
            .rev()
            .filter(|e| e.partner == partner)
            .take(n)
            .collect()
    }

    /// All entries (for end-of-run dumping by the experiment harness).
    pub fn entries(&self) -> impl Iterator<Item = &DyadicEntry> {
        self.entries.iter()
    }

    /// Number of recorded interactions.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the history is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::AgentId;
    use uuid::Uuid;

    fn id() -> AgentId {
        AgentId(Uuid::new_v4())
    }

    #[test]
    fn ring_buffer_caps_size() {
        let mut h = DyadicHistory::new(3);
        let p = id();
        for tick in 0..5u64 {
            h.push(DyadicEntry {
                partner: p,
                my_action: "cooperate".into(),
                partner_action: "defect".into(),
                tick,
            });
        }
        assert_eq!(h.len(), 3, "capacity enforced");
        let ticks: Vec<u64> = h.entries().map(|e| e.tick).collect();
        assert_eq!(ticks, vec![2, 3, 4], "oldest evicted");
    }

    #[test]
    fn recent_with_filters_and_orders() {
        let mut h = DyadicHistory::new(10);
        let (a, b) = (id(), id());
        for (tick, partner) in [(0u64, a), (1, b), (2, a), (3, a), (4, b)] {
            h.push(DyadicEntry {
                partner,
                my_action: "cooperate".into(),
                partner_action: "defect".into(),
                tick,
            });
        }
        // Newest 2 with `a` are ticks 3 then 2.
        let recent = h.recent_with(a, 2);
        let ticks: Vec<u64> = recent.iter().map(|e| e.tick).collect();
        assert_eq!(ticks, vec![3, 2]);
    }
}
