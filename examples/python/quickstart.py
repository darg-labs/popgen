import gymnasium as gym

import popgen_gym  # noqa: F401  (registers the Popgen/* IDs)
from popgen_gym.policies import ipd_tit_for_tat

env = gym.make("Popgen/Reciprocity-v0")
obs, info = env.reset(seed=1000)
total, done = 0.0, False
while not done:
    action = ipd_tit_for_tat(env, obs, None)  # or env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward
    done = terminated or truncated
print(f"tit-for-tat: return {total:.0f} over {info['tick']} ticks")
