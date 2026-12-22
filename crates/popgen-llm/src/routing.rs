//! Decision-tier routing: policies, budget, and the tiered router.
//!
//! A [`RoutingPolicy`] decides which [`Tier`] serves each agent's decision; the
//! [`TieredRouter`] resolves those tiers against an [`LlmService`] — issuing
//! cached lookups, archetype-batched calls (T2), and full per-agent calls (T3) —
//! and implements the runtime's [`DecisionRouter`]. Concrete routing logic lives
//! here (in `popgen-llm`) to preserve the `popgen-llm → popgen-runtime`
//! dependency direction.

use async_trait::async_trait;
use futures::future::join_all;
use popgen_core::cognitive::NeedState;
use popgen_core::AgentId;
use popgen_runtime::integration::{
    AgentFeatures, Decision, DecisionRequest, DecisionRouter, RoutedDecision, RoutingTickInfo,
    SharedLlmService, Tier,
};
use std::collections::HashMap;

use crate::archetype::{ArchetypeClusterer, KMeansClusterer};

/// Dimensionality of the routing feature vector: 5 needs + pleasure + arousal +
/// extraversion. Shared by clustering and the learned policy.
pub const FEATURE_DIM: usize = 8;

/// Canonical feature vector for clustering / learned routing (all in ~[0, 1]).
pub fn feature_vector(f: &AgentFeatures) -> [f32; FEATURE_DIM] {
    [
        f.needs[0],
        f.needs[1],
        f.needs[2],
        f.needs[3],
        f.needs[4],
        (f.pleasure + 1.0) * 0.5,
        (f.arousal + 1.0) * 0.5,
        f.extraversion,
    ]
}

/// Per-request context a policy may consult when choosing a tier.
pub struct RouteContext {
    /// Current tick index.
    pub tick: u64,
    /// Whether this request already has a cached decision.
    pub cache_hit: bool,
}

/// Chooses the decision tier (and a budget priority) for a single request.
pub trait RoutingPolicy: Send + Sync {
    /// Pick a tier for `request` given `ctx`.
    fn route(&self, request: &DecisionRequest, ctx: &RouteContext) -> Tier;

    /// Priority for budget demotion: higher = more deserving of an expensive
    /// tier. Defaults to a constant (all requests equal → demote by id order).
    fn priority(&self, _request: &DecisionRequest, _ctx: &RouteContext) -> f32 {
        0.5
    }

    /// Stable name for logging/metrics.
    fn name(&self) -> &str;
}

/// Always routes to a fixed tier — the anchor points of the cost/fidelity
/// frontier (all-T0, all-T1, all-T2, all-T3).
pub struct StaticPolicy {
    /// The tier every request is routed to.
    pub tier: Tier,
}

impl StaticPolicy {
    /// Create a static policy pinned to `tier`.
    pub fn new(tier: Tier) -> Self {
        Self { tier }
    }
}

impl RoutingPolicy for StaticPolicy {
    fn route(&self, _request: &DecisionRequest, _ctx: &RouteContext) -> Tier {
        self.tier
    }
    fn name(&self) -> &str {
        "static"
    }
}

/// Adaptive policy: spend expensive tiers only on uncertain/novel decisions.
///
/// Uncertainty combines (a) **need conflict** — how close the two most urgent
/// (lowest) needs are, so a clear single need is "easy" and balanced competing
/// needs are "hard" — and (b) **novelty** — a cache miss. Confident & familiar
/// decisions are served cheaply (cache/heuristic); ambiguous or novel ones
/// escalate to batched or full LLM calls.
pub struct ThresholdPolicy {
    /// Uncertainty at/above this routes to at least T2 (batched).
    pub t_low: f32,
    /// Uncertainty at/above this routes to T3 (full call).
    pub t_high: f32,
    /// How much a cache miss (novelty) bumps uncertainty.
    pub novelty_weight: f32,
}

impl Default for ThresholdPolicy {
    fn default() -> Self {
        Self {
            t_low: 0.3,
            t_high: 0.6,
            novelty_weight: 0.15,
        }
    }
}

impl ThresholdPolicy {
    fn uncertainty(&self, request: &DecisionRequest, ctx: &RouteContext) -> f32 {
        let needs = request.features.needs;
        let min = needs.iter().copied().fold(f32::INFINITY, f32::min);
        let mean = needs.iter().sum::<f32>() / needs.len() as f32;
        // Clarity = how far the most-urgent (lowest) need sits below the mean. A
        // clear single driver → the heuristic is confident (low ambiguity); flat
        // needs → no obvious choice, so personality/context (the LLM's edge)
        // matters most (high ambiguity). A cache miss adds a small novelty bump.
        let clarity = (mean - min).clamp(0.0, 1.0);
        let ambiguity = (1.0 - 2.0 * clarity).clamp(0.0, 1.0);
        let novelty = if ctx.cache_hit { 0.0 } else { 1.0 };
        (ambiguity + self.novelty_weight * novelty).clamp(0.0, 1.0)
    }
}

impl RoutingPolicy for ThresholdPolicy {
    fn route(&self, request: &DecisionRequest, ctx: &RouteContext) -> Tier {
        if ctx.cache_hit {
            return Tier::T1Cache;
        }
        let u = self.uncertainty(request, ctx);
        if u >= self.t_high {
            Tier::T3Full
        } else if u >= self.t_low {
            Tier::T2Batch
        } else {
            Tier::T0Heuristic
        }
    }
    fn priority(&self, request: &DecisionRequest, ctx: &RouteContext) -> f32 {
        self.uncertainty(request, ctx)
    }
    fn name(&self) -> &str {
        "threshold"
    }
}

/// Learned routing policy: a logistic regression predicting the probability
/// that the cheap heuristic will *disagree* with the full LLM for a decision.
///
/// High predicted divergence → route to T3 (the LLM's edge matters); low → T0
/// (the heuristic suffices). With a [`Budget`], the highest-divergence agents
/// keep T3 — i.e. spend the LLM budget exactly where it changes the outcome.
/// This is the RQ5 contribution; weights are trained offline on a reference run.
pub struct LearnedPolicy {
    weights: [f32; FEATURE_DIM],
    bias: f32,
    /// Predicted divergence probability at/above which to route to T3.
    threshold: f32,
}

impl LearnedPolicy {
    /// Build from trained weights, bias, and a T3 decision threshold.
    pub fn new(weights: [f32; FEATURE_DIM], bias: f32, threshold: f32) -> Self {
        Self {
            weights,
            bias,
            threshold,
        }
    }

    /// Predicted P(heuristic disagrees with LLM) for this request.
    fn divergence_prob(&self, request: &DecisionRequest) -> f32 {
        let x = feature_vector(&request.features);
        let mut z = self.bias;
        for (w, xi) in self.weights.iter().zip(x.iter()) {
            z += w * xi;
        }
        1.0 / (1.0 + (-z).exp())
    }
}

impl RoutingPolicy for LearnedPolicy {
    fn route(&self, request: &DecisionRequest, ctx: &RouteContext) -> Tier {
        if ctx.cache_hit {
            return Tier::T1Cache;
        }
        if self.divergence_prob(request) >= self.threshold {
            Tier::T3Full
        } else {
            Tier::T0Heuristic
        }
    }
    fn priority(&self, request: &DecisionRequest, _ctx: &RouteContext) -> f32 {
        self.divergence_prob(request)
    }
    fn name(&self) -> &str {
        "learned"
    }
}

/// Per-tick budget on expensive full (T3) LLM calls.
///
/// When more requests want T3 than the cap allows, the lowest-priority ones are
/// demoted to `demote_to`. The demotion target is a meaningful experimental
/// knob: demoting to T2 (archetype batch) inherits batching error, whereas
/// demoting to T0 (heuristic) falls back to the often-faithful heuristic.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    /// Maximum full (T3) calls allowed per tick.
    pub max_full_calls_per_tick: usize,
    /// Tier the over-budget (lowest-priority) requests are demoted to.
    pub demote_to: Tier,
}

impl Budget {
    /// Budget that demotes over-budget T3 requests to T2 (archetype batch).
    pub fn per_tick(max_full_calls_per_tick: usize) -> Self {
        Self {
            max_full_calls_per_tick,
            demote_to: Tier::T2Batch,
        }
    }

    /// Set the demotion target (e.g. `Tier::T0Heuristic`).
    pub fn demoting_to(mut self, tier: Tier) -> Self {
        self.demote_to = tier;
        self
    }
}

/// Resolves a [`RoutingPolicy`] against an [`LlmService`], applying a budget and
/// archetype batching, and returns one [`RoutedDecision`] per agent.
pub struct TieredRouter<P: RoutingPolicy> {
    llm: SharedLlmService,
    policy: P,
    clusterer: Box<dyn ArchetypeClusterer>,
    /// Probability an agent deviates from its cluster's decision to its own
    /// need-driven heuristic (the documented T2 per-agent variation knob).
    variation_prob: f32,
    budget: Option<Budget>,
}

struct Planned {
    id: AgentId,
    req: DecisionRequest,
    tier: Tier,
    priority: f32,
}

impl<P: RoutingPolicy> TieredRouter<P> {
    /// Build a router with default clustering (k=16) and 15% T2 variation.
    pub fn new(llm: SharedLlmService, policy: P) -> Self {
        Self {
            llm,
            policy,
            clusterer: Box::new(KMeansClusterer::default()),
            variation_prob: 0.15,
            budget: None,
        }
    }

    /// Set the archetype clusterer used for T2.
    pub fn with_clusterer(mut self, clusterer: Box<dyn ArchetypeClusterer>) -> Self {
        self.clusterer = clusterer;
        self
    }

    /// Use k-means clustering with `k` archetypes for T2.
    pub fn with_clusters(mut self, k: usize) -> Self {
        self.clusterer = Box::new(KMeansClusterer::new(k));
        self
    }

    /// Set the T2 per-agent variation probability (0 disables variation).
    pub fn with_variation(mut self, prob: f32) -> Self {
        self.variation_prob = prob.clamp(0.0, 1.0);
        self
    }

    /// Cap full (T3) calls per tick, demoting the excess to T2.
    pub fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Apply per-agent variation to a cluster's shared decision.
    fn vary(&self, base: &Decision, req: &DecisionRequest, tick: u64) -> Decision {
        if self.variation_prob <= 0.0
            || deterministic_unit(req.agent_id, tick) >= self.variation_prob
        {
            return base.clone();
        }
        // Deviate to this agent's individual heuristic action.
        let needs = NeedState {
            physiological: req.features.needs[0],
            safety: req.features.needs[1],
            social: req.features.needs[2],
            esteem: req.features.needs[3],
            financial: req.features.needs[4],
        };
        let mut d = base.clone();
        d.action = needs.heuristic_action().to_string();
        d.reasoning = Some("archetype variation: deviated to individual heuristic".to_string());
        d
    }
}

#[async_trait]
impl<P: RoutingPolicy> DecisionRouter for TieredRouter<P> {
    async fn decide_batch(
        &self,
        info: &RoutingTickInfo,
        requests: Vec<(AgentId, DecisionRequest)>,
    ) -> Vec<(AgentId, RoutedDecision)> {
        // 1. Plan: pick a desired tier + priority per request.
        let mut items: Vec<Planned> = requests
            .into_iter()
            .map(|(id, req)| {
                let cache_hit = self.llm.check_cache(&req).is_some();
                let ctx = RouteContext {
                    tick: info.tick,
                    cache_hit,
                };
                let tier = self.policy.route(&req, &ctx);
                let priority = self.policy.priority(&req, &ctx);
                Planned {
                    id,
                    req,
                    tier,
                    priority,
                }
            })
            .collect();

        // 2. Budget: demote the lowest-priority T3 requests to T2.
        if let Some(b) = self.budget {
            let mut t3: Vec<usize> = items
                .iter()
                .enumerate()
                .filter(|(_, it)| it.tier == Tier::T3Full)
                .map(|(i, _)| i)
                .collect();
            if t3.len() > b.max_full_calls_per_tick {
                t3.sort_by(|&a, &c| {
                    items[c]
                        .priority
                        .partial_cmp(&items[a].priority)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(items[a].id.0.cmp(&items[c].id.0))
                });
                for &i in t3.iter().skip(b.max_full_calls_per_tick) {
                    items[i].tier = b.demote_to;
                }
            }
        }

        let mut results: HashMap<AgentId, RoutedDecision> = HashMap::with_capacity(items.len());
        let mut full_calls: Vec<usize> = Vec::new(); // indices needing a full LLM call
        let mut batch_idx: Vec<usize> = Vec::new(); // indices for T2 batching

        // 3. Resolve cheap tiers; collect work for T2/T3.
        for (i, it) in items.iter().enumerate() {
            match it.tier {
                Tier::T0Heuristic => {
                    results.insert(it.id, RoutedDecision::heuristic(Tier::T0Heuristic));
                }
                Tier::T1Cache => match self.llm.check_cache(&it.req) {
                    Some(d) => {
                        results.insert(it.id, RoutedDecision::llm(Tier::T1Cache, d));
                    }
                    None => full_calls.push(i), // miss escalates to a full call
                },
                Tier::T2Batch => batch_idx.push(i),
                Tier::T3Full => full_calls.push(i),
            }
        }

        // 4. T2: cluster the batch, one call per cluster, fan out with variation.
        if !batch_idx.is_empty() {
            let sub: Vec<(AgentId, DecisionRequest)> = batch_idx
                .iter()
                .map(|&i| (items[i].id, items[i].req.clone()))
                .collect();
            let labels = self.clusterer.assign(&sub);
            let num_clusters = labels.iter().copied().max().map(|m| m + 1).unwrap_or(0);

            // Representative request per non-empty cluster (first member).
            let mut rep_of: Vec<Option<usize>> = vec![None; num_clusters];
            for (si, &lab) in labels.iter().enumerate() {
                if rep_of[lab].is_none() {
                    rep_of[lab] = Some(si);
                }
            }
            let reps: Vec<(usize, DecisionRequest)> = rep_of
                .iter()
                .enumerate()
                .filter_map(|(c, r)| r.map(|si| (c, sub[si].1.clone())))
                .collect();

            // One LLM call per cluster, concurrently.
            let calls = reps.iter().map(|(_, req)| self.llm.decide(req.clone()));
            let decided = join_all(calls).await;
            let mut cdec: HashMap<usize, Option<Decision>> = HashMap::new();
            for ((c, _), d) in reps.into_iter().zip(decided) {
                cdec.insert(c, d.ok());
            }

            for (si, &lab) in labels.iter().enumerate() {
                let (id, req) = &sub[si];
                let routed = match cdec.get(&lab) {
                    Some(Some(dec)) => {
                        RoutedDecision::llm(Tier::T2Batch, self.vary(dec, req, info.tick))
                    }
                    _ => RoutedDecision::heuristic(Tier::T2Batch),
                };
                results.insert(*id, routed);
            }
        }

        // 5. T3 (and T1 misses): concurrent full calls.
        if !full_calls.is_empty() {
            let calls = full_calls
                .iter()
                .map(|&i| self.llm.decide(items[i].req.clone()));
            let decided = join_all(calls).await;
            for (&i, res) in full_calls.iter().zip(decided) {
                let routed = match res {
                    Ok(d) => RoutedDecision::llm(Tier::T3Full, d),
                    Err(_) => RoutedDecision::heuristic(Tier::T3Full),
                };
                results.insert(items[i].id, routed);
            }
        }

        // 6. Emit in input order.
        items
            .into_iter()
            .map(|it| {
                let rd = results
                    .remove(&it.id)
                    .unwrap_or_else(|| RoutedDecision::heuristic(Tier::T0Heuristic));
                (it.id, rd)
            })
            .collect()
    }
}

/// Deterministic pseudo-random value in [0, 1) from an agent id and tick.
fn deterministic_unit(id: AgentId, tick: u64) -> f32 {
    let u = id.0.as_u128();
    let mut z = ((u as u64) ^ ((u >> 64) as u64) ^ tick.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f32) / ((1u64 << 53) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockLlmService;
    use popgen_runtime::integration::AgentFeatures;
    use std::sync::Arc;

    fn req(needs: [f32; 5]) -> (AgentId, DecisionRequest) {
        let id = AgentId::new();
        (
            id,
            DecisionRequest {
                agent_id: id,
                archetype: Default::default(),
                features: AgentFeatures {
                    needs,
                    ..Default::default()
                },
                system_prompt: "p".into(),
                situation: "s".into(),
                memories: vec![],
                needs_summary: "n".into(),
                emotions_summary: "calm".into(),
                available_actions: vec!["eat".into()],
                context: Default::default(),
            },
        )
    }

    fn info() -> RoutingTickInfo {
        RoutingTickInfo {
            tick: 0,
            time: jiff::Timestamp::now(),
        }
    }

    #[tokio::test]
    async fn t2_batches_into_few_calls() {
        let mock = Arc::new(MockLlmService::new().with_response(Decision {
            action: "work".into(),
            ..Default::default()
        }));
        let llm: SharedLlmService = mock.clone();
        let router = TieredRouter::new(llm, StaticPolicy::new(Tier::T2Batch))
            .with_clusters(4)
            .with_variation(0.0);

        // Two tight, well-separated groups → ~2 clusters → ~2 calls for 100 agents.
        let batch: Vec<_> = (0..100)
            .map(|i| if i < 50 { req([0.1; 5]) } else { req([0.9; 5]) })
            .collect();
        let out = router.decide_batch(&info(), batch).await;

        assert_eq!(out.len(), 100, "every agent gets a decision");
        assert!(
            mock.call_count() >= 1 && mock.call_count() <= 4,
            "got {} calls",
            mock.call_count()
        );
        assert!(out.iter().all(|(_, r)| r.tier == Tier::T2Batch));
    }

    #[tokio::test]
    async fn budget_caps_full_calls() {
        let mock = Arc::new(MockLlmService::new());
        let llm: SharedLlmService = mock.clone();
        let router = TieredRouter::new(llm, StaticPolicy::new(Tier::T3Full))
            .with_clusters(1)
            .with_budget(Budget::per_tick(10));

        let batch: Vec<_> = (0..50)
            .map(|i| req([(i as f32) / 50.0, 0.5, 0.5, 0.5, 0.5]))
            .collect();
        let out = router.decide_batch(&info(), batch).await;

        assert_eq!(out.len(), 50);
        // 10 T3 calls (the cap) + 1 batched call for the 40 demoted to a single
        // cluster = 11; without the budget it would have been 50.
        assert_eq!(
            mock.call_count(),
            11,
            "budget should cap T3 and batch the rest"
        );
    }

    #[test]
    fn threshold_policy_reaches_all_tiers() {
        let p = ThresholdPolicy::default();
        let hit = RouteContext {
            tick: 0,
            cache_hit: true,
        };
        let miss = RouteContext {
            tick: 0,
            cache_hit: false,
        };
        let clear = req([0.0, 0.95, 0.95, 0.95, 0.95]).1; // one dominant need
        let balanced = req([0.5, 0.5, 0.9, 0.9, 0.9]).1; // two equally urgent needs

        assert_eq!(p.route(&clear, &hit), Tier::T1Cache);
        assert_eq!(p.route(&clear, &miss), Tier::T0Heuristic);
        assert_eq!(p.route(&balanced, &miss), Tier::T3Full);
    }
}
