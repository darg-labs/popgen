---
title: "The Cognitive Model"
description: "Understanding emotions, needs, and memory in PopGen agents"
pubDate: 2026-05-02
author: "PopGen Team"
tags: ["cognitive", "emotions", "needs", "memory"]
---

PopGen agents are more than simple NPCs. Each agent maintains a rich internal state that drives their behavior and decision-making.

## Emotional State (PAD Model)

Agent emotions are modeled using the **PAD (Pleasure-Arousal-Dominance)** framework:

- **Pleasure (-1 to +1)**: How happy or unhappy the agent feels
- **Arousal (-1 to +1)**: How excited or calm the agent is
- **Dominance (-1 to +1)**: How in-control or submissive the agent feels

These three dimensions combine to create a wide spectrum of emotional experiences. For example, a high-pleasure, low-arousal, high-dominance state represents contentment, while low-pleasure, high-arousal, low-dominance represents anxiety.

## Needs Hierarchy (Maslow-Inspired)

Agent needs are inspired by Maslow's hierarchy, adapted for social simulation:

1. **Physiological** (food, water, rest)
2. **Safety** (security, shelter, health)
3. **Social** (friendship, belonging, community)
4. **Esteem** (respect, recognition, achievement)
5. **Financial** (income, resources, stability)

Each need ranges from 0.0 (critically unsatisfied) to 1.0 (fully satisfied). Agents prioritize actions that address their most urgent needs.

## Memory System

Agents maintain a stream of memories that influence their decisions:

- **Episodic memories**: Specific events and interactions
- **Emotional tagging**: Memories are tagged with the emotion felt at the time
- **Decay**: Older memories fade in importance unless reinforced
- **Retrieval**: The LLM prompt includes recent memories to ground decisions

## Traits (Big Five)

Each agent has a personality profile based on the Big Five model:

- **Openness**: Curiosity and creativity
- **Conscientiousness**: Organization and dependability
- **Extraversion**: Sociability and energy
- **Agreeableness**: Cooperation and trust
- **Neuroticism**: Emotional stability

Traits influence how agents respond to situations and form relationships.
