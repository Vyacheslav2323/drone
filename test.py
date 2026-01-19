import time
import mujoco
import mujoco.viewer
import numpy as np

try:
    import glfw  # pip package
    KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE = glfw.KEY_UP, glfw.KEY_DOWN, glfw.KEY_LEFT, glfw.KEY_RIGHT, glfw.KEY_SPACE
except Exception:
    # fallback GLFW keycodes
    KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE = 265, 264, 263, 262, 32

model = mujoco.MjModel.from_xml_path("model.xml")
data = mujoco.MjData(model)

# ctrl vector (size = model.nu)
u = [0.0] * model.nu

# tune these
STEP = 1.0          # how much each key press changes control
U_MIN = [-2, -2, -3]   # clamp per actuator (ax, ay, az)
U_MAX = [2, 2, 6]

spool_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "spool_pos")
spool_pos = 0.0
SPOOL_STEP = 0.1

def clamp(i):
    u[i] = max(U_MIN[i], min(U_MAX[i], u[i]))

def key_callback(keycode):
    # Map arrows to x/z. Add more mappings as needed.
    if keycode == KEY_LEFT:
        u[0] -= STEP  # ax 
        clamp(0)
    elif keycode == KEY_RIGHT:
        u[0] += STEP  # ax
        clamp(0)
    elif keycode == KEY_UP:
        u[2] += STEP  # az (upward)
        clamp(2)
    elif keycode == KEY_DOWN:
        u[2] -= STEP  # az
        clamp(2)
    elif keycode == KEY_SPACE:
        global spool_pos
        spool_pos = min(1.0, spool_pos + SPOOL_STEP)

    # Optional: reset controls with 'R'
    elif isinstance(keycode, int) and 0 <= keycode < 256 and chr(keycode).lower() == "r":
        for i in range(min(3, model.nu)):
            u[i] = 0.0


with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    while viewer.is_running():
        data.ctrl[0] = u[0]
        data.ctrl[1] = u[1]
        HOVER = model.body_mass.sum() * 9.81
        data.ctrl[2] = HOVER + u[2]
        if spool_id != -1:
            data.ctrl[spool_id] = spool_pos
        mujoco.mj_step(model, data)
        drone_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "drone")
        target_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_marker")
        payload_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload")
        target_xy = model.geom_pos[target_geom][:2]
        payload_xy = data.xpos[payload_body][:2]
        rmse = np.sqrt(np.mean((target_xy - payload_xy) ** 2))
        print(rmse)
        viewer.sync()
        time.sleep(0.01)
