# Roadmap

What PopGen is working on, by horizon. Every line has an issue: comment on it
to claim it (see [`CONTRIBUTING.md`](CONTRIBUTING.md)). The same issues are on the
[Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1), with area, size and priority.

## Now

Ready to start now; the most valuable first.

- Train a multi-agent learner where four learners compete for the same districts, and report it on sealed seeds. ([#24](https://github.com/darg-labs/popgen/issues/24))
- Document how to add a spatial task end to end. ([#35](https://github.com/darg-labs/popgen/issues/35))
- Render SpatialReciprocity episodes as an animation, like Commute's. ([#33](https://github.com/darg-labs/popgen/issues/33))
- Add a worked example that decodes the spatial observations. ([#36](https://github.com/darg-labs/popgen/issues/36))
- Test whether the SpatialReciprocity PPO agent learned anything beyond where to go, with a district-aware always-defect control. ([#45](https://github.com/darg-labs/popgen/issues/45))
- Measure steps per second for every environment and PettingZoo factory, with a committed receipt. ([#60](https://github.com/darg-labs/popgen/issues/60))
- Unit-test the statistics behind every confidence interval and p-value. ([#48](https://github.com/darg-labs/popgen/issues/48))
- Test the NumPy loader that runs the committed PPO agents. ([#49](https://github.com/darg-labs/popgen/issues/49))
- Bring the package README and the PettingZoo docs up to date with the spatial tasks. ([#41](https://github.com/darg-labs/popgen/issues/41))
- Rewrite the website's Getting Started page around the Gymnasium quickstart. ([#42](https://github.com/darg-labs/popgen/issues/42))
- Add a runnable PettingZoo quickstart, checked in CI. ([#43](https://github.com/darg-labs/popgen/issues/43))

## Next

After the current work; scoped and ready for a contributor.

- Give Wellbeing an exact or provable upper bound, so its headroom is known. ([#28](https://github.com/darg-labs/popgen/issues/28))
- Add an evacuation task: a whole population heading for a few capacity-limited exits. ([#29](https://github.com/darg-labs/popgen/issues/29))
- Re-run the Commute PPO agent over several training seeds, so its result is more than one run. ([#26](https://github.com/darg-labs/popgen/issues/26))
- Add a Commute variant whose background commuters re-route around congestion. ([#32](https://github.com/darg-labs/popgen/issues/32))
- Add a text rendering to the spatial environments. ([#34](https://github.com/darg-labs/popgen/issues/34))
- Build the stated minimum Rust version in CI. ([#38](https://github.com/darg-labs/popgen/issues/38))
- Add a crowd-crossing task: a robot reaches a goal through pedestrians and pays for entering their personal space. ([#50](https://github.com/darg-labs/popgen/issues/50))
- Report social-navigation metrics (path efficiency, crowd exposure, closest approach) for spatial episodes. ([#51](https://github.com/darg-labs/popgen/issues/51))
- Test whether a recurrent policy learns partner-specific cooperation on SpatialReciprocity. ([#57](https://github.com/darg-labs/popgen/issues/57))
- Add a held-out variant of Reciprocity. ([#59](https://github.com/darg-labs/popgen/issues/59))
- Export recorded episodes as MCAP for Foxglove and other robotics viewers. ([#53](https://github.com/darg-labs/popgen/issues/53))
- Add an image rendering so Gymnasium's RecordVideo works. ([#56](https://github.com/darg-labs/popgen/issues/56))
- Serve the world graph from the API so clients can draw the city. ([#55](https://github.com/darg-labs/popgen/issues/55))
- Test the AEC conversion of the PettingZoo factories. ([#44](https://github.com/darg-labs/popgen/issues/44))
- Report tick duration and active agents from the metrics endpoint. ([#46](https://github.com/darg-labs/popgen/issues/46))
- Ship type stubs for the compiled module. ([#47](https://github.com/darg-labs/popgen/issues/47))

## Later

Larger or open-ended.

- Measure a locally run, pinned open-weights LLM agent on the reciprocity tasks. ([#27](https://github.com/darg-labs/popgen/issues/27))
- Add a market task where trading partners' prices cluster by district. ([#30](https://github.com/darg-labs/popgen/issues/30))
- Run the spatial tasks on real street networks, with the data licence handled. ([#31](https://github.com/darg-labs/popgen/issues/31))
- Test determinism on macOS and Linux arm64. ([#39](https://github.com/darg-labs/popgen/issues/39))
- Replay recorded spatial episodes in the web viewer. ([#40](https://github.com/darg-labs/popgen/issues/40))
- Test whether training Commute PPO across randomised cities closes its held-out gap. ([#58](https://github.com/darg-labs/popgen/issues/58))
- Add a multi-learner Commute where learners' own traffic counts toward congestion. ([#52](https://github.com/darg-labs/popgen/issues/52))
- Publish the background population over ROS 2 for testing social-navigation stacks. ([#54](https://github.com/darg-labs/popgen/issues/54))
