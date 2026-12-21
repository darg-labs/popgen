# Roadmap

What PopGen is working on, by horizon. Every line has an issue: comment on it
to claim it (see [`CONTRIBUTING.md`](CONTRIBUTING.md)). The same issues are on the
[Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1), with area, size and priority.

## Now

Ready to start now; the most valuable first.

- Train a multi-agent learner where four learners compete for the same districts, and report it on sealed seeds. ([#24](https://github.com/darg-labs/popgen/issues/24))
- Place a learned agent between the district-aware heuristic and the oracle on SpatialReciprocity. ([#25](https://github.com/darg-labs/popgen/issues/25))
- Document how to add a spatial task end to end. ([#35](https://github.com/darg-labs/popgen/issues/35))
- Clear the cargo-deny advisories and check them in CI. ([#37](https://github.com/darg-labs/popgen/issues/37))
- Render SpatialReciprocity episodes as an animation, like Commute's. ([#33](https://github.com/darg-labs/popgen/issues/33))
- Add a worked example that decodes the spatial observations. ([#36](https://github.com/darg-labs/popgen/issues/36))

## Next

After the current work; scoped and ready for a contributor.

- Give Wellbeing an exact or provable upper bound, so its headroom is known. ([#28](https://github.com/darg-labs/popgen/issues/28))
- Add an evacuation task: a whole population heading for a few capacity-limited exits. ([#29](https://github.com/darg-labs/popgen/issues/29))
- Re-run the Commute PPO agent over several training seeds, so its result is more than one run. ([#26](https://github.com/darg-labs/popgen/issues/26))
- Add a Commute variant whose background commuters re-route around congestion. ([#32](https://github.com/darg-labs/popgen/issues/32))
- Add a text rendering to the spatial environments. ([#34](https://github.com/darg-labs/popgen/issues/34))
- Build the stated minimum Rust version in CI. ([#38](https://github.com/darg-labs/popgen/issues/38))

## Later

Larger or open-ended.

- Measure a locally run, pinned open-weights LLM agent on the reciprocity tasks. ([#27](https://github.com/darg-labs/popgen/issues/27))
- Add a market task where trading partners' prices cluster by district. ([#30](https://github.com/darg-labs/popgen/issues/30))
- Run the spatial tasks on real street networks, with the data licence handled. ([#31](https://github.com/darg-labs/popgen/issues/31))
- Test determinism on macOS and Linux arm64. ([#39](https://github.com/darg-labs/popgen/issues/39))
- Replay recorded spatial episodes in the web viewer. ([#40](https://github.com/darg-labs/popgen/issues/40))
