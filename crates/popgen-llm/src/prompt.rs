//! Prompt templates and formatting

use popgen_runtime::integration::DecisionRequest;

/// Default system prompt template
pub const DEFAULT_SYSTEM_PROMPT: &str = r#"You are simulating a human-like agent in a social simulation.
You must respond with a JSON object containing your decision.

Your response MUST be valid JSON with this structure:
{
  "action": "chosen_action",
  "parameters": {},
  "reasoning": "brief explanation",
  "internal_thought": "what you're thinking",
  "dialogue": "what you say (if speaking)",
  "confidence": 0.8
}

Guidelines:
- Choose actions that reflect human behavior and motivations
- Consider your current needs and emotional state
- Be consistent with your personality and past actions
- Keep dialogue natural and concise
"#;

/// Format a decision request into messages for the API
pub fn format_messages(request: &DecisionRequest) -> Vec<Message> {
    let mut messages = Vec::new();

    // System message (persona)
    let system_content = if request.system_prompt.is_empty() {
        DEFAULT_SYSTEM_PROMPT.to_string()
    } else {
        format!("{}\n\n{}", DEFAULT_SYSTEM_PROMPT, request.system_prompt)
    };
    messages.push(Message::system(system_content));

    // User message (current situation)
    let user_content = format_user_prompt(request);
    messages.push(Message::user(user_content));

    messages
}

/// Format the user prompt
fn format_user_prompt(request: &DecisionRequest) -> String {
    let mut parts = Vec::new();

    // Current situation
    parts.push(format!("Current situation: {}", request.situation));

    // Needs
    if !request.needs_summary.is_empty() {
        parts.push(format!("Your current needs: {}", request.needs_summary));
    }

    // Emotions
    if !request.emotions_summary.is_empty() {
        parts.push(format!(
            "Your emotional state: {}",
            request.emotions_summary
        ));
    }

    // Recent memories
    if !request.memories.is_empty() {
        let memories_str = request
            .memories
            .iter()
            .take(5)
            .map(|m| format!("- {}", m))
            .collect::<Vec<_>>()
            .join("\n");
        parts.push(format!("Recent memories:\n{}", memories_str));
    }

    // Available actions
    if !request.available_actions.is_empty() {
        let actions_str = request.available_actions.join(", ");
        parts.push(format!("Available actions: {}", actions_str));
    }

    // Additional context
    if !request.context.is_empty() {
        for (key, value) in &request.context {
            parts.push(format!("{}: {}", key, value));
        }
    }

    parts.push("\nWhat do you do? Respond with JSON.".to_string());

    parts.join("\n\n")
}

/// A chat message
#[derive(Debug, Clone, serde::Serialize)]
pub struct Message {
    /// Role (system, user, assistant)
    pub role: String,
    /// Content
    pub content: String,
}

impl Message {
    /// Create a system message
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    /// Create a user message
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    /// Create an assistant message
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

/// Estimate token count for a string (rough approximation)
/// Uses ~4 characters per token as a heuristic
pub fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

/// Estimate tokens for messages
pub fn estimate_messages_tokens(messages: &[Message]) -> usize {
    messages
        .iter()
        .map(|m| {
            // Add overhead for message structure
            estimate_tokens(&m.content) + 4
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::{AgentId, ArchetypeId};
    use std::collections::HashMap;
    use uuid::Uuid;

    #[test]
    fn test_format_messages() {
        let request = DecisionRequest {
            agent_id: AgentId(Uuid::new_v4()),
            archetype: ArchetypeId(1),
            features: popgen_runtime::integration::AgentFeatures::default(),
            system_prompt: "You are a friendly shopkeeper.".to_string(),
            situation: "A customer walks into your shop.".to_string(),
            memories: vec!["Sold an item earlier".to_string()],
            needs_summary: "feeling good".to_string(),
            emotions_summary: "happy".to_string(),
            available_actions: vec!["greet".to_string(), "wait".to_string()],
            context: HashMap::new(),
        };

        let messages = format_messages(&request);

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[1].role, "user");
        assert!(messages[1].content.contains("customer walks into"));
    }

    #[test]
    fn test_estimate_tokens() {
        // Rough estimate: 4 chars per token
        assert_eq!(estimate_tokens("hello"), 2);
        assert_eq!(estimate_tokens("hello world"), 3);
        assert_eq!(estimate_tokens(""), 0);
    }
}
