import os
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

from env import DroneTether2DEnv

def make_env():
    xml_path = os.path.join(os.path.dirname(__file__), "model.xml")
    return DroneTether2DEnv(xml_path=xml_path, render_mode=None, episode_steps=1000)

n_envs = 16
venv = DummyVecEnv([make_env for _ in range(n_envs)])
venv = VecMonitor(venv)
venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)

model = PPO(
    "MlpPolicy",
    venv,
    learning_rate=1e-3,
    n_steps=2048,
    batch_size=512,
    n_epochs=10,
    gamma=0.9995,
    gae_lambda=0.995,
    clip_range=0.2,
    vf_coef=0.5,
    ent_coef=0.0,
    max_grad_norm=0.5,
    policy_kwargs=dict(
        activation_fn=th.nn.Tanh,
        net_arch=[256, 256],
    ),
    verbose=1,
)

model.learn(total_timesteps=1_500_000)
model.save("ppo_tether2d")
venv.save("ppo_tether2d_vecnorm.pkl")
