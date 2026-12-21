//! Personality traits based on the Big Five model

/// Big Five personality traits
///
/// Each trait is normalized to [0.0, 1.0] where:
/// - 0.0 = low expression of trait
/// - 0.5 = average
/// - 1.0 = high expression of trait
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Traits {
    /// Openness to experience
    /// High: creative, curious, open to new ideas
    /// Low: practical, conventional, prefers routine
    pub openness: f32,

    /// Conscientiousness
    /// High: organized, dependable, disciplined
    /// Low: flexible, spontaneous, careless
    pub conscientiousness: f32,

    /// Extraversion
    /// High: outgoing, energetic, talkative
    /// Low: reserved, solitary, quiet
    pub extraversion: f32,

    /// Agreeableness
    /// High: cooperative, trusting, helpful
    /// Low: competitive, skeptical, challenging
    pub agreeableness: f32,

    /// Neuroticism (emotional instability)
    /// High: anxious, moody, emotionally reactive
    /// Low: calm, stable, resilient
    pub neuroticism: f32,
}

impl Traits {
    /// Create traits with all values set to the population average (0.5)
    pub fn average() -> Self {
        Self {
            openness: 0.5,
            conscientiousness: 0.5,
            extraversion: 0.5,
            agreeableness: 0.5,
            neuroticism: 0.5,
        }
    }

    /// Create random traits using the given RNG
    ///
    /// Uses Box-Muller transform to generate approximately normal distribution
    pub fn random(rng: &mut impl rand::Rng) -> Self {
        // Simple Box-Muller transform for normal distribution
        let mut normal = || {
            let u1: f64 = rng.gen::<f64>().max(1e-10); // Avoid log(0)
            let u2: f64 = rng.gen::<f64>();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            // Normalize to [0, 1] with mean 0.5 and std 0.15
            ((z * 0.15 + 0.5) as f32).clamp(0.0, 1.0)
        };

        Self {
            openness: normal(),
            conscientiousness: normal(),
            extraversion: normal(),
            agreeableness: normal(),
            neuroticism: normal(),
        }
    }

    /// Create random traits with simple uniform distribution
    pub fn random_uniform(rng: &mut impl rand::Rng) -> Self {
        Self {
            openness: rng.gen(),
            conscientiousness: rng.gen(),
            extraversion: rng.gen(),
            agreeableness: rng.gen(),
            neuroticism: rng.gen(),
        }
    }

    /// Clamp all trait values to valid range [0.0, 1.0]
    pub fn clamp(&mut self) {
        self.openness = self.openness.clamp(0.0, 1.0);
        self.conscientiousness = self.conscientiousness.clamp(0.0, 1.0);
        self.extraversion = self.extraversion.clamp(0.0, 1.0);
        self.agreeableness = self.agreeableness.clamp(0.0, 1.0);
        self.neuroticism = self.neuroticism.clamp(0.0, 1.0);
    }
}
