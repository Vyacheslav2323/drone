from stable_baselines3 import PPO
from env import DroneTetherEnv

env = DroneTetherEnv(xml_path="model.xml", render_mode=None, episode_steps=800)
model = PPO.load("ppo_drop")

obs, _ = env.reset()
for step in range(800):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if (step % 50) == 0:
        print("rmse:", info["rmse"])
    if terminated or truncated:
        obs, _ = env.reset()