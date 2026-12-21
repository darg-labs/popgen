//! End-to-end M1 check: a TieredRouter wired into the runtime actually drives
//! agent decisions (Pass A snapshot → async route → Pass C apply).

use std::sync::Arc;
use std::time::Duration;

use popgen_core::agent::CoreState;
use popgen_llm::{MockLlmService, StaticPolicy, TieredRouter};
use popgen_runtime::integration::{Decision, SharedLlmService, Tier};
use popgen_runtime::{RuntimeBuilder, RuntimeConfig};

#[tokio::test]
async fn routed_sim_applies_llm_decisions() {
    // A mock LLM that always chooses "work".
    let decision = Decision {
        action: "work".to_string(),
        ..Default::default()
    };
    let llm: SharedLlmService = Arc::new(MockLlmService::new().with_response(decision));
    let router = Arc::new(TieredRouter::new(llm, StaticPolicy::new(Tier::T3Full)));

    let runtime = RuntimeBuilder::new()
        .config(RuntimeConfig {
            ticks_per_second: 50,
            seed: 1,
            ..RuntimeConfig::default()
        })
        .decision_router(router)
        .build()
        .expect("build runtime");

    let handle = runtime.handle();

    // Spawn a few agents before the runtime is moved into the run task.
    let mut ids = Vec::new();
    for i in 0..5 {
        let core = CoreState {
            name: format!("a{i}"),
            ..Default::default()
        };
        ids.push(runtime.spawn_agent_at(core, 10.0, 10.0));
    }

    let run = tokio::spawn(async move { runtime.run().await });
    handle.start().await.unwrap();

    // Wait for a few ticks to elapse (so every agent has been routed).
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while handle.tick() < 3 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "tick loop did not advance"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // The routed decision ("work") must have been applied.
    let full = handle.get_agent(&ids[0]).await.expect("query agent");
    assert_eq!(
        full.current_activity.as_deref(),
        Some("work"),
        "LLM decision should drive the agent's activity"
    );

    handle.shutdown().await.ok();
    let _ = run.await;
}

#[tokio::test]
async fn no_router_falls_back_to_heuristic() {
    // Without a router, agents must still run via the built-in heuristic.
    let runtime = RuntimeBuilder::new()
        .config(RuntimeConfig {
            ticks_per_second: 50,
            seed: 1,
            ..RuntimeConfig::default()
        })
        .build()
        .expect("build runtime");

    let handle = runtime.handle();
    let core = CoreState {
        name: "solo".to_string(),
        ..Default::default()
    };
    let id = runtime.spawn_agent_at(core, 10.0, 10.0);

    let run = tokio::spawn(async move { runtime.run().await });
    handle.start().await.unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while handle.tick() < 3 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "tick loop did not advance"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Heuristic assigns one of the canonical activities (not None).
    let full = handle.get_agent(&id).await.expect("query agent");
    assert!(
        full.current_activity.is_some(),
        "heuristic should set an activity"
    );

    handle.shutdown().await.ok();
    let _ = run.await;
}
