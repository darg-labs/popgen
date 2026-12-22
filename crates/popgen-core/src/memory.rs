//! Memory system based on Stanford Generative Agents architecture

use crate::ids::MemoryId;
use jiff::Timestamp;

/// A single memory in the agent's memory stream
#[derive(Clone, Debug)]
pub struct Memory {
    /// Unique identifier
    pub id: MemoryId,

    /// Natural language description of the memory
    pub description: String,

    /// When this memory was created
    pub created_at: Timestamp,

    /// When this memory was last accessed/retrieved
    pub last_accessed: Timestamp,

    /// Importance score (0.0 to 10.0)
    pub importance: f32,

    /// Embedding vector ID for semantic similarity search
    /// Stored separately in embedding index for efficiency
    pub embedding_id: Option<u64>,

    /// Type of memory
    pub kind: MemoryKind,

    /// IDs of related memories (for reflection chains)
    pub related_memories: Vec<MemoryId>,
}

impl Memory {
    /// Create a new observation memory
    pub fn observation(description: impl Into<String>, importance: f32) -> Self {
        let now = Timestamp::now();
        Self {
            id: MemoryId::new(),
            description: description.into(),
            created_at: now,
            last_accessed: now,
            importance: importance.clamp(0.0, 10.0),
            embedding_id: None,
            kind: MemoryKind::Observation,
            related_memories: Vec::new(),
        }
    }

    /// Create a new reflection memory
    pub fn reflection(
        description: impl Into<String>,
        importance: f32,
        source_memories: Vec<MemoryId>,
    ) -> Self {
        let now = Timestamp::now();
        Self {
            id: MemoryId::new(),
            description: description.into(),
            created_at: now,
            last_accessed: now,
            importance: importance.clamp(0.0, 10.0),
            embedding_id: None,
            kind: MemoryKind::Reflection,
            related_memories: source_memories,
        }
    }

    /// Create a new plan memory
    pub fn plan(description: impl Into<String>, importance: f32) -> Self {
        let now = Timestamp::now();
        Self {
            id: MemoryId::new(),
            description: description.into(),
            created_at: now,
            last_accessed: now,
            importance: importance.clamp(0.0, 10.0),
            embedding_id: None,
            kind: MemoryKind::Plan,
            related_memories: Vec::new(),
        }
    }

    /// Mark this memory as accessed (updates last_accessed timestamp)
    pub fn touch(&mut self) {
        self.last_accessed = Timestamp::now();
    }
}

/// Type of memory in the memory stream
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MemoryKind {
    /// Raw observation/experience
    #[default]
    Observation,
    /// Higher-level reflection synthesized from other memories
    Reflection,
    /// Future intention or plan
    Plan,
}

/// Memory retrieval scoring weights
#[derive(Clone, Copy, Debug)]
pub struct RetrievalWeights {
    /// Weight for recency score
    pub recency: f32,
    /// Weight for importance score
    pub importance: f32,
    /// Weight for relevance score
    pub relevance: f32,
}

impl Default for RetrievalWeights {
    fn default() -> Self {
        // Stanford Generative Agents uses equal weights
        Self {
            recency: 1.0,
            importance: 1.0,
            relevance: 1.0,
        }
    }
}

/// Configuration for memory retrieval
#[derive(Clone, Debug)]
pub struct RetrievalConfig {
    /// Scoring weights
    pub weights: RetrievalWeights,

    /// Decay factor for recency (applied per hour)
    /// Stanford uses 0.995
    pub recency_decay: f32,

    /// Maximum number of memories to retrieve
    pub max_results: usize,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            weights: RetrievalWeights::default(),
            recency_decay: 0.995,
            max_results: 10,
        }
    }
}

/// Configuration for reflection triggering
#[derive(Clone, Debug)]
pub struct ReflectionConfig {
    /// Importance sum threshold to trigger reflection
    pub importance_threshold: f32,

    /// Number of questions to generate during reflection
    pub num_questions: usize,

    /// Maximum depth of reflection chains
    pub max_depth: usize,
}

impl Default for ReflectionConfig {
    fn default() -> Self {
        Self {
            importance_threshold: 150.0,
            num_questions: 3,
            max_depth: 3,
        }
    }
}
