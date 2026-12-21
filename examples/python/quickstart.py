import gymnasium as gym

import popgen_gym  # noqa: F401  (registers the Popgen/* IDs)
from popgen_gym.policies import cm_congestion_aware

env = gym.make("Popgen/Commute-v0")
obs, info = env.reset(seed=7)
total, done = 0.0, False
while not done:
    action = cm_congestion_aware(env, obs, None)  # or env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward
    done = terminated or truncated
status = f"arrived at tick {info['tick']}" if info["arrived"] else "did not arrive"
print(f"congestion-aware routing: {status} (deadline {info['deadline']}), return {total:.1f}")
