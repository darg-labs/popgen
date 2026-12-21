//! Cognitive model: emotions, needs, and mental state

/// Emotional state using the PAD (Pleasure-Arousal-Dominance) model
///
/// Each dimension ranges from -1.0 to 1.0
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct EmotionalState {
    /// Pleasure/Valence: negative (-1) to positive (+1)
    /// -1.0 = unhappy, sad, annoyed
    /// +1.0 = happy, pleased, satisfied
    pub pleasure: f32,

    /// Arousal: calm (-1) to excited (+1)
    /// -1.0 = relaxed, calm, sleepy
    /// +1.0 = stimulated, excited, alert
    pub arousal: f32,

    /// Dominance: submissive (-1) to dominant (+1)
    /// -1.0 = controlled, influenced, submissive
    /// +1.0 = controlling, influential, dominant
    pub dominance: f32,
}

impl EmotionalState {
    /// Neutral emotional state
    pub fn neutral() -> Self {
        Self {
            pleasure: 0.0,
            arousal: 0.0,
            dominance: 0.0,
        }
    }

    /// Decay emotions toward neutral over time
    pub fn decay(&mut self, factor: f32) {
        self.pleasure *= factor;
        self.arousal *= factor;
        self.dominance *= factor;
    }

    /// Clamp all values to valid range [-1.0, 1.0]
    pub fn clamp(&mut self) {
        self.pleasure = self.pleasure.clamp(-1.0, 1.0);
        self.arousal = self.arousal.clamp(-1.0, 1.0);
        self.dominance = self.dominance.clamp(-1.0, 1.0);
    }

    /// Convert to a human-readable description
    pub fn describe(&self) -> &'static str {
        // Simplified emotion mapping based on PAD values
        match (
            self.pleasure > 0.3,
            self.arousal > 0.3,
            self.dominance > 0.0,
        ) {
            (true, true, true) => "excited",
            (true, true, false) => "surprised",
            (true, false, true) => "relaxed",
            (true, false, false) => "calm",
            (false, true, true) => "angry",
            (false, true, false) => "afraid",
            (false, false, true) => "bored",
            (false, false, false) => "sad",
        }
    }
}

/// Maslow-inspired needs hierarchy
///
/// Each need ranges from 0.0 (fully unsatisfied) to 1.0 (fully satisfied)
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct NeedState {
    /// Physiological needs (food, water, sleep)
    pub physiological: f32,

    /// Safety and security needs
    pub safety: f32,

    /// Social/belonging needs (relationships, community)
    pub social: f32,

    /// Esteem needs (respect, recognition)
    pub esteem: f32,

    /// Financial security
    pub financial: f32,
}

impl Default for NeedState {
    fn default() -> Self {
        Self {
            physiological: 0.8,
            safety: 0.7,
            social: 0.5,
            esteem: 0.5,
            financial: 0.5,
        }
    }
}

impl NeedState {
    /// Get the most urgent (lowest) need
    pub fn most_urgent(&self) -> (&'static str, f32) {
        let needs = [
            ("physiological", self.physiological),
            ("safety", self.safety),
            ("social", self.social),
            ("esteem", self.esteem),
            ("financial", self.financial),
        ];

        needs
            .into_iter()
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap()
    }

    /// Need-driven heuristic action: the action that addresses the most urgent
    /// need, or "walk" (wander) when all needs are comfortably satisfied.
    ///
    /// Shared by the runtime's heuristic tier and the router's T2 per-agent
    /// variation so the two cannot drift apart. Returns one of the canonical
    /// activity keywords (eat / sleep / talk / work / walk).
    pub fn heuristic_action(&self) -> &'static str {
        let (need, value) = self.most_urgent();
        if value > 0.7 {
            return "walk";
        }
        match need {
            "physiological" => "eat",
            "safety" => "sleep",
            "social" => "talk",
            "esteem" | "financial" => "work",
            _ => "walk",
        }
    }

    /// Decay needs over time (needs become less satisfied)
    pub fn decay(&mut self, factors: NeedDecayFactors) {
        self.physiological = (self.physiological - factors.physiological).max(0.0);
        self.safety = (self.safety - factors.safety).max(0.0);
        self.social = (self.social - factors.social).max(0.0);
        self.esteem = (self.esteem - factors.esteem).max(0.0);
        self.financial = (self.financial - factors.financial).max(0.0);
    }
}

/// Decay rates for each need per time unit
#[derive(Clone, Copy, Debug)]
pub struct NeedDecayFactors {
    /// Decay of the physiological need (hunger, rest)
    pub physiological: f32,
    /// Decay of the safety need
    pub safety: f32,
    /// Decay of the social need
    pub social: f32,
    /// Decay of the esteem need
    pub esteem: f32,
    /// Decay of the financial need
    pub financial: f32,
}

impl Default for NeedDecayFactors {
    fn default() -> Self {
        Self {
            physiological: 0.01,
            safety: 0.005,
            social: 0.008,
            esteem: 0.003,
            financial: 0.002,
        }
    }
}
