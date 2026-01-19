import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

class DroneTether2DEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(self, xml_path="model.xml", render_mode=None, episode_steps=1000):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.render_mode = render_mode
        self.episode_steps = int(episode_steps)
        self.dt = float(self.model.opt.timestep)

        # IDs
        self.drone_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drone")
        self.payload_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "payload")
        self.target_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_marker")

        self.AX = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "ax")
        self.AY = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "ay")
        # Joint adr
        self.jx_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "jx")
        self.hinge_x_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hinge_x")
        self.jx_adr = int(self.model.jnt_qposadr[self.jx_id])
        self.hinge_x_adr = int(self.model.jnt_qposadr[self.hinge_x_id])
        self.jy_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "jy")
        self.hinge_y_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hinge_y")
        self.jy_adr = int(self.model.jnt_qposadr[self.jy_id])
        self.hinge_y_adr = int(self.model.jnt_qposadr[self.hinge_y_id])
        self._step_count = 0

        # Wind (OU)
        self.wind_enabled = True
        self.wind_tau = 1.5
        self.wind_sigma = 0.15
        self.wind_x = 0.0
        self.wind_y = 0.0
        self.wind_base = 0.0
        self.last_wind_fx = 0.0
        self.last_wind_fy = 0.0
        
        # Target (fixed or randomized)
        self.target_x = 0.0
        self.target_y = 0.0
        self.random_target = True
        self.target_range = (-1.5, 1.5)

        # Action: motor control [x, y] forces
        self.action_space = spaces.Box(low=np.array([3.0, 3.0], dtype=np.float32),
                                       high=np.array([3.0, 3.0], dtype=np.float32),
                                       dtype=np.float32)

        # Obs: [drone_x, drone_xdot, hinge_angle, hinge_angvel, payload_x, payload_xdot, target_x]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32)

    def _get_state(self):
        # Drone x from qpos, xdot from qvel
        drone_x = float(self.data.qpos[self.jx_adr])
        drone_xdot = float(self.data.qvel[self.jx_adr])

        drone_y = float(self.data.qpos[self.jy_adr])
        drone_ydot = float(self.data.qvel[self.jy_adr])
        # Hinge angle and rate
        theta_x = float(self.data.qpos[self.hinge_x_adr])
        theta_x_dot = float(self.data.qvel[self.hinge_x_adr])
        
        theta_y = float(self.data.qpos[self.hinge_y_adr])
        theta_y_dot = float(self.data.qvel[self.hinge_y_adr])
        # Payload position / velocity (world)
        payload_x = float(self.data.xpos[self.payload_body][0])
        payload_y = float(self.data.xpos[self.payload_body][1])
        payload_xdot = float(self.data.cvel[self.payload_body][3])  # linear vel x in world
        payload_ydot = float(self.data.cvel[self.payload_body][4])
        return np.array([drone_x, drone_y, drone_xdot, drone_ydot, theta_x, theta_y, theta_x_dot, theta_y_dot, payload_x, payload_y, payload_xdot, payload_ydot, self.target_x, self.target_y],
                        dtype=np.float32)

    def _update_target_geom(self):
        self.model.geom_pos[self.target_geom, 0] = float(self.target_x)
        self.model.geom_pos[self.target_geom, 1] = float(self.target_y)
        self.model.geom_pos[self.target_geom, 2] = 0.0

    def _update_wind(self):
        if not self.wind_enabled:
            self.wind_x = 0.0
            self.wind_y = 0.0
            return

        dt = self.dt
        nx = float(self.np_random.normal())
        ny = float(self.np_random.normal())

        self.wind_x += (-(self.wind_x / self.wind_tau) * dt
                        + self.wind_sigma * np.sqrt(dt) * nx)
        self.wind_y += (-(self.wind_y / self.wind_tau) * dt
                        + self.wind_sigma * np.sqrt(dt) * ny)

        self.wind_base_x = 0.0
        self.wind_base_y = 0.0

    def _apply_wind(self):
        self.data.xfrc_applied[:, :] = 0.0
        if not self.wind_enabled:
            return

        Fx = float(self.wind_base_x + self.wind_x)
        Fy = float(self.wind_base_y + self.wind_y)

        self.data.xfrc_applied[self.drone_body, 0] = Fx
        self.data.xfrc_applied[self.drone_body, 1] = Fy
        self.data.xfrc_applied[self.payload_body, 0] = 0.8 * Fx
        self.data.xfrc_applied[self.payload_body, 1] = 0.8 * Fy


    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        self.wind = 0.0
        self.last_wind_fx = 0.0
        self.last_wind_fy = 0.0
        mujoco.mj_resetData(self.model, self.data)

        # Target
        if self.random_target:
            self.target_x = float(self.np_random.uniform(self.target_range[0], self.target_range[1]))
            self.target_y = float(self.np_random.uniform(self.target_range[0], self.target_range[1]))
        else:
            self.target_x = 0.0
            self.target_y = 0.0
        self._update_target_geom()

        # Initial drone x and pendulum angle (small)
        self.data.qpos[self.jx_adr] = float(self.np_random.uniform(-0.2, 0.2))
        self.data.qpos[self.hinge_x_adr] = float(self.np_random.uniform(-0.2, 0.2))
        self.data.qvel[self.jx_adr] = 0.0
        self.data.qvel[self.hinge_x_adr] = 0.0

        self.data.qpos[self.jy_adr] = float(self.np_random.uniform(-0.2, 0.2))
        self.data.qpos[self.hinge_y_adr] = float(self.np_random.uniform(-0.2, 0.2))
        self.data.qvel[self.jy_adr] = 0.0
        self.data.qvel[self.hinge_y_adr] = 0.0

        mujoco.mj_forward(self.model, self.data)
        return self._get_state(), {}

    def step(self, action):
        self._step_count += 1

        u_x = float(np.clip(action[0], -5.0, 5.0))
        u_y = float(np.clip(action[1], -5.0, 5.0))
        self.data.ctrl[self.AX] = u_x
        self.data.ctrl[self.AY] = u_y

        self._update_wind()
        self._apply_wind()

        mujoco.mj_step(self.model, self.data)

        s = self._get_state()
        payload_x = float(s[8])
        payload_xdot = float(s[10])
        
        payload_y = float(s[9])
        payload_ydot = float(s[11])
        
        target_x_actual = float(self.data.geom_xpos[self.target_geom][0])
        target_y_actual = float(self.data.geom_xpos[self.target_geom][1])
        
        err_x = payload_x - target_x_actual
        err_y = payload_y - target_y_actual
        err = np.sqrt(err_x**2 + err_y**2)

        # Reward: keep payload at target and still
        reward = -(err**2) - 0.001 * (payload_xdot**2 + payload_ydot**2) - 0.001 * (u_x**2 + u_y**2)

        # Small hold bonus if very close and nearly still
        if err < 0.02:
            reward += 0.1
            print("+1")
        else:
            reward -= 0.1
            print("lox")
        # Termination logic
        terminated = False
        truncated = (self._step_count >= self.episode_steps)

        info = {"err": float(err), "err_x": float(err_x), "err_y": float(err_y), "payload_x": payload_x, "payload_y": payload_y, "target_x": target_x_actual, "target_y": target_y_actual, "u_x": u_x, "u_y": u_y}
        return s, float(reward), terminated, truncated, info
