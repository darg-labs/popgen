//! Archetype clustering for batched (T2) decisions.
//!
//! Groups a tick's decision requests into at most `k` archetypes so the router
//! can issue one LLM call per cluster instead of one per agent. Clustering is
//! **deterministic and order-independent**: the result depends only on the set
//! of feature vectors, not the order Pass A happened to collect them in (the
//! agent map is a `HashMap`), preserving run reproducibility.

use popgen_core::AgentId;
use popgen_runtime::integration::DecisionRequest;
use std::cmp::Ordering;

/// Feature dimensionality: 5 needs + pleasure + arousal + extraversion.
const DIM: usize = 8;

/// Assigns each request in a batch to an archetype cluster index.
pub trait ArchetypeClusterer: Send + Sync {
    /// Returns a cluster index per input request, aligned with input order.
    /// Indices are in `0..k` for some `k <= requests.len()`.
    fn assign(&self, requests: &[(AgentId, DecisionRequest)]) -> Vec<usize>;
}

/// Deterministic, order-independent k-means over agent feature vectors.
pub struct KMeansClusterer {
    /// Target number of clusters (capped at the batch size).
    pub k: usize,
    /// Lloyd iterations.
    pub iters: usize,
}

impl KMeansClusterer {
    /// Create a clusterer targeting `k` archetypes.
    pub fn new(k: usize) -> Self {
        Self {
            k: k.max(1),
            iters: 8,
        }
    }
}

impl Default for KMeansClusterer {
    fn default() -> Self {
        Self::new(16)
    }
}

fn feature_vec(req: &DecisionRequest) -> [f32; DIM] {
    let f = &req.features;
    [
        f.needs[0],
        f.needs[1],
        f.needs[2],
        f.needs[3],
        f.needs[4],
        (f.pleasure + 1.0) * 0.5, // map -1..1 -> 0..1 for comparable scale
        (f.arousal + 1.0) * 0.5,
        f.extraversion,
    ]
}

fn dist2(a: &[f32; DIM], b: &[f32; DIM]) -> f32 {
    let mut s = 0.0;
    for i in 0..DIM {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// Nearest centroid index, with a deterministic low-index tie-break.
fn nearest(point: &[f32; DIM], centroids: &[[f32; DIM]]) -> usize {
    let mut best = 0;
    let mut best_d = f32::INFINITY;
    for (i, c) in centroids.iter().enumerate() {
        let d = dist2(point, c);
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

impl ArchetypeClusterer for KMeansClusterer {
    fn assign(&self, requests: &[(AgentId, DecisionRequest)]) -> Vec<usize> {
        let n = requests.len();
        if n == 0 {
            return Vec::new();
        }
        let k = self.k.max(1).min(n);
        let fvs: Vec<[f32; DIM]> = requests.iter().map(|(_, r)| feature_vec(r)).collect();
        if k == 1 {
            return vec![0; n];
        }

        // Order-independent deterministic init: sort feature vectors lexically
        // and pick k evenly-spaced seeds. Sorting removes any dependence on the
        // (HashMap) collection order.
        let mut sorted = fvs.clone();
        sorted.sort_by(lexical_cmp);
        let mut centroids: Vec<[f32; DIM]> = (0..k).map(|i| sorted[i * n / k]).collect();

        for _ in 0..self.iters {
            let mut sums = vec![[0.0f32; DIM]; k];
            let mut counts = vec![0u32; k];
            for fv in &fvs {
                let c = nearest(fv, &centroids);
                for d in 0..DIM {
                    sums[c][d] += fv[d];
                }
                counts[c] += 1;
            }
            for c in 0..k {
                if counts[c] > 0 {
                    for d in 0..DIM {
                        centroids[c][d] = sums[c][d] / counts[c] as f32;
                    }
                }
                // Empty clusters keep their previous centroid.
            }
        }

        fvs.iter().map(|fv| nearest(fv, &centroids)).collect()
    }
}

/// Total (lexical) ordering over feature vectors, treating NaN as equal.
fn lexical_cmp(a: &[f32; DIM], b: &[f32; DIM]) -> Ordering {
    for i in 0..DIM {
        match a[i].partial_cmp(&b[i]) {
            Some(Ordering::Equal) | None => continue,
            Some(o) => return o,
        }
    }
    Ordering::Equal
}

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::agent::CoreState;
    use popgen_runtime::integration::{AgentFeatures, DecisionRequest};

    fn req(needs: [f32; 5]) -> (AgentId, DecisionRequest) {
        let id = CoreState::default().id;
        let mut r = DecisionRequest {
            agent_id: id,
            archetype: Default::default(),
            features: AgentFeatures {
                needs,
                ..Default::default()
            },
            system_prompt: String::new(),
            situation: String::new(),
            memories: vec![],
            needs_summary: String::new(),
            emotions_summary: String::new(),
            available_actions: vec![],
            context: Default::default(),
        };
        r.agent_id = AgentId::new();
        (r.agent_id, r)
    }

    #[test]
    fn separates_two_obvious_groups() {
        // Two tight groups far apart in need-space should land in distinct clusters.
        let mut batch = Vec::new();
        for _ in 0..10 {
            batch.push(req([0.9, 0.9, 0.9, 0.9, 0.9]));
        }
        for _ in 0..10 {
            batch.push(req([0.1, 0.1, 0.1, 0.1, 0.1]));
        }
        let c = KMeansClusterer::new(2);
        let labels = c.assign(&batch);
        assert_eq!(labels.len(), 20);
        // First 10 share a label; last 10 share another; the two differ.
        assert!(labels[..10].iter().all(|&l| l == labels[0]));
        assert!(labels[10..].iter().all(|&l| l == labels[10]));
        assert_ne!(labels[0], labels[10]);
    }

    #[test]
    fn assignment_is_order_independent() {
        let mut batch = Vec::new();
        for i in 0..30 {
            let v = (i as f32) / 30.0;
            batch.push(req([v, 1.0 - v, 0.5, v, 0.5]));
        }
        let c = KMeansClusterer::new(4);
        let labels_a = c.assign(&batch);

        // Reverse the batch; each request must keep the same cluster centroid,
        // so labels track the requests, not their positions.
        let mut reversed = batch.clone();
        reversed.reverse();
        let labels_b = c.assign(&reversed);
        let labels_b_realigned: Vec<usize> = labels_b.into_iter().rev().collect();
        assert_eq!(labels_a, labels_b_realigned);
    }
}
