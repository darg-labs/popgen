//! Offline training for the learned router (RQ5).
//!
//! A logistic regression predicts, from an agent's features, the probability
//! that the cheap heuristic will *disagree* with the full LLM. Trained on a
//! reference (full-LLM) run: each decision is a sample whose label is whether
//! the need-driven heuristic action differs from the LLM's. Kept in-Rust (no
//! Python sidecar) so training is reproducible and self-contained.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// Trained logistic-regression weights for [`popgen_llm::LearnedPolicy`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Weights {
    /// One weight per feature (length = popgen_llm::FEATURE_DIM).
    pub weights: Vec<f32>,
    /// Bias term.
    pub bias: f32,
    /// Divergence-probability threshold for routing to T3.
    pub threshold: f32,
}

fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

/// Train logistic regression by full-batch gradient descent with L2 and
/// class-balancing (divergence is rare, so positives are upweighted).
pub fn train_logreg(
    samples: &[(Vec<f32>, f32)],
    dim: usize,
    epochs: usize,
    lr: f32,
    l2: f32,
) -> (Vec<f32>, f32) {
    let mut w = vec![0.0f32; dim];
    let mut b = 0.0f32;
    if samples.is_empty() {
        return (w, b);
    }
    let n = samples.len() as f32;
    let pos = samples.iter().filter(|(_, y)| *y > 0.5).count().max(1) as f32;
    let neg = (n - pos).max(1.0);
    let pos_w = neg / pos; // upweight the rare "diverges" class

    for _ in 0..epochs {
        let mut gw = vec![0.0f32; dim];
        let mut gb = 0.0f32;
        for (x, y) in samples {
            let mut z = b;
            for i in 0..dim {
                z += w[i] * x[i];
            }
            let p = sigmoid(z);
            let cw = if *y > 0.5 { pos_w } else { 1.0 };
            let err = (p - y) * cw;
            for i in 0..dim {
                gw[i] += err * x[i];
            }
            gb += err;
        }
        for i in 0..dim {
            w[i] -= lr * (gw[i] / n + l2 * w[i]);
        }
        b -= lr * gb / n;
    }
    (w, b)
}

/// Train a one-vs-rest multiclass classifier (a logistic regression per class).
/// This is the distilled action predictor (M7): features → the LLM's action.
pub fn train_multiclass(
    samples: &[(Vec<f32>, usize)],
    num_classes: usize,
    dim: usize,
    epochs: usize,
    lr: f32,
    l2: f32,
) -> Vec<(Vec<f32>, f32)> {
    (0..num_classes)
        .map(|c| {
            let binary: Vec<(Vec<f32>, f32)> = samples
                .iter()
                .map(|(x, y)| (x.clone(), if *y == c { 1.0 } else { 0.0 }))
                .collect();
            train_logreg(&binary, dim, epochs, lr, l2)
        })
        .collect()
}

/// Predicted class = argmax of the per-class logits.
pub fn predict_class(models: &[(Vec<f32>, f32)], x: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (i, (w, b)) in models.iter().enumerate() {
        let mut z = *b;
        for j in 0..w.len() {
            z += w[j] * x[j];
        }
        if z > best_score {
            best_score = z;
            best = i;
        }
    }
    best
}

/// Training-set accuracy and positive rate, for a quick sanity report.
pub fn report(samples: &[(Vec<f32>, f32)], w: &[f32], b: f32, threshold: f32) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut correct = 0usize;
    let mut pos = 0usize;
    for (x, y) in samples {
        let mut z = b;
        for i in 0..w.len() {
            z += w[i] * x[i];
        }
        let pred = if sigmoid(z) >= threshold { 1.0 } else { 0.0 };
        if (pred - y).abs() < 0.5 {
            correct += 1;
        }
        if *y > 0.5 {
            pos += 1;
        }
    }
    (
        correct as f64 / samples.len() as f64,
        pos as f64 / samples.len() as f64,
    )
}

/// Save weights as JSON.
pub fn save(weights: &Weights, path: &Path) -> anyhow::Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(weights)?)?;
    Ok(())
}

/// Load weights from JSON.
pub fn load(path: &Path) -> anyhow::Result<Weights> {
    let s = std::fs::read_to_string(path)?;
    Ok(serde_json::from_str(&s)?)
}
