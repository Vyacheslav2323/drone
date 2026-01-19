import time
import os
import numpy as np
import mujoco
import mujoco.viewer

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import DroneTether2DEnv

MODEL_PATH = "ppo_tether2d.zip"
VN_PATH = "ppo_tether2d_vecnorm.pkl"


def make_env():
    xml_path = os.path.join(os.path.dirname(__file__), "model.xml")
    return DroneTether2DEnv(xml_path=xml_path, render_mode=None, episode_steps=2000)


def wind_force_xy(env) -> np.ndarray:
    # matches your _apply_wind()
    Fx = float(getattr(env, "wind_base_x", 0.0) + getattr(env, "wind_x", 0.0))
    Fy = float(getattr(env, "wind_base_y", 0.0) + getattr(env, "wind_y", 0.0))
    return np.array([Fx, Fy], dtype=np.float64)


def main():
    venv = DummyVecEnv([make_env])
    venv = VecNormalize.load(VN_PATH, venv)
    venv.training = False
    venv.norm_reward = False

    model = PPO.load(MODEL_PATH, env=venv)

    obs = venv.reset()
    base_env = venv.envs[0]

    dt = float(base_env.model.opt.timestep)

    # Arrow styling
    arrow_width = 0.02      # visual thickness
    arrow_scale = 0.25      # length per unit of |wind force|
    arrow_max_len = 2.0     # cap length
    anchor_z_offset = 1.0   # place arrow above drone

    with mujoco.viewer.launch_passive(base_env.model, base_env.data) as viewer:
        while viewer.is_running():
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = venv.step(action)

            # ---- WIND ARROW UPDATE (viewer overlay) ----
            Fxy = wind_force_xy(base_env)
            Fx, Fy = float(Fxy[0]), float(Fxy[1])

            # Arrow points INTO wind, so opposite of applied force
            d = np.array([Fx, Fy, 0.0], dtype=np.float64)
            mag = float(np.linalg.norm(d))

            with viewer.lock():
                if mag < 1e-8 or not getattr(base_env, "wind_enabled", True):
                    viewer.user_scn.ngeom = 0
                else:
                    d /= mag
                    length = min(arrow_max_len, arrow_scale * mag)

                    # Anchor at drone position (world), slightly above
                    a = np.array(base_env.data.xpos[base_env.drone_body], dtype=np.float64)
                    a[2] += anchor_z_offset

                    b = a + 10*d * length

                    # Create a single arrow geom in the user scene
                    g = viewer.user_scn.geoms[0]
                    mujoco.mjv_connector(
                        g,
                        mujoco.mjtGeom.mjGEOM_ARROW,
                        arrow_width,
                        a,
                        b,
                    )
                    g.rgba[:] = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
                    viewer.user_scn.ngeom = 1
            # -------------------------------------------

            viewer.sync()
            time.sleep(dt)

            # DummyVecEnv returns arrays
            if bool(done[0]):
                obs = venv.reset()


if __name__ == "__main__":
    main()
