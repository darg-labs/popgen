---
title: "LLM Archetypes and Scaling"
description: "How PopGen uses language models to power agent decision-making at scale"
pubDate: 2026-05-03
author: "PopGen Team"
tags: ["llm", "scaling", "archetypes", "architecture"]
---

PopGen's most powerful feature is its integration with Large Language Models (LLMs) for agent decision-making. This article explains how the system works and how it scales.

## Provider Architecture

PopGen supports multiple LLM providers through a pluggable trait system:

- **OpenAI**: GPT-4, GPT-3.5-turbo, and compatible APIs
- **Ollama**: Self-hosted or cloud models including Llama, Qwen, and Mistral
- **Anthropic**: Claude models (coming soon)
- **Mock**: For testing and development

The default provider is **Ollama Cloud** with the `minimax-text-01-v2` model, offering a good balance of capability and cost.

## Decision Pipeline

When an agent needs to make a decision:

1. **Context Gathering**: The runtime collects the agent's current state, memories, needs, and emotions
2. **Prompt Formatting**: A structured prompt is created with the system persona and user situation
3. **LLM Request**: The prompt is sent to the configured provider
4. **Response Parsing**: The JSON response is parsed into a structured decision
5. **Action Execution**: The runtime executes the chosen action

## Caching and Performance

To make real-time simulation feasible, PopGen implements several optimizations:

- **Decision Cache**: LRU cache with TTL prevents redundant LLM calls
- **Batching**: Multiple agent decisions are grouped into a single batch request
- **Rate Limiting**: RPM and TPM limits prevent provider throttling
- **Circuit Breaker**: Automatic failover when a provider becomes unavailable

## Scaling Horizontally

For large simulations (1000+ agents), PopGen supports:

- **Cluster mode**: Distribute agents across multiple worker nodes
- **Region partitioning**: Agents in different regions run on different workers
- **LLM load balancing**: Round-robin across multiple LLM instances

## Archetype System

Agents are grouped into **archetypes** that share the same system prompt and behavioral guidelines. This allows you to create distinct populations (e.g., shopkeepers, students, police officers) with different decision-making styles.
