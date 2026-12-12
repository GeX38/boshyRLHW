import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

import boshy_env
from boshy_env.memory import MemoryReadError, TUTORIAL_ROOM


WIDTH, HEIGHT = 112, 80
FRAME_STACK = 4
ACTIONS = (
    (0, 0, 0, 0, 0),
    (1, 0, 0, 0, 0),
    (0, 1, 0, 0, 0),
    (0, 0, 1, 0, 0),
    (1, 0, 1, 0, 0),
    (0, 1, 1, 0, 0),
    (0, 0, 0, 1, 0),
    (0, 1, 0, 1, 0),
    (0, 1, 1, 1, 0),
    (0, 0, 0, 0, 1),
    (0, 1, 0, 0, 1),
)


class PixelBoshy(gym.Wrapper):
    def __init__(self, env, *, wait_for_tutorial=False, restore_save=None):
        super().__init__(env)
        self.wait_for_tutorial = wait_for_tutorial
        self.restore_save = restore_save
        self.left_tutorial = False
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(
            0, 255, (FRAME_STACK + 1, HEIGHT, WIDTH), np.uint8,
        )

    def _frame(self):
        image = Image.fromarray(self.env.render()).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        r, g, b = np.asarray(image, dtype=np.int16).transpose(2, 0, 1)
        yellow = (r > 110) & (g > 95) & (r - b > 45) & (g - b > 40)
        return np.asarray(image.convert("L")), yellow.astype(np.uint8) * 255

    def reset(self, *, seed=None, options=None):
        standard_start = self.restore_save is not None and not (options and options.get("keep_position"))
        if standard_start:
            self.restore_save()
        if self.left_tutorial and self.wait_for_tutorial:
            print("Вернись к исходной точке туториала в окне Boshy.", flush=True)
            while True:
                try:
                    if self.unwrapped.telemetry.read().room == TUTORIAL_ROOM:
                        break
                except MemoryReadError:
                    pass
                time.sleep(0.25)
        for _ in range(3):
            _, info = self.env.reset(seed=seed, options=options)
            if info.get("reset_type") != "current_checkpoint":
                break
            time.sleep(0.15)
            _, settled = self.env.reset(options={"keep_position": True})
            settled.update(reset_type=info["reset_type"], reset_ack=info["reset_ack"])
            info = settled
            if info["game_frame"] < 60:
                break
        else:
            raise RuntimeError("Сохранение не загрузилось. Проверь, что окно игры активно.")
        if standard_start and info["x"] != 32:
            raise RuntimeError("Исходный старт не восстановился. Открой первый слот заново.")
        self.left_tutorial = False
        frame, accent = self._frame()
        self.frames = np.repeat(frame[None], FRAME_STACK, axis=0)
        return np.concatenate((self.frames, accent[None])), info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Неизвестное действие {action}")
        _, reward, terminated, truncated, info = self.env.step(ACTIONS[action])
        self.left_tutorial = info.get("out_of_scope", False) or info.get("is_success", False)
        frame, accent = self._frame()
        self.frames = np.concatenate((self.frames[1:], frame[None]))
        return np.concatenate((self.frames, accent[None])), reward, terminated, truncated, info


def make_env():
    env = gym.make("BoshyTutorial-v0", render_mode="rgb_array")
    try:
        save = env.unwrapped.telemetry.exe_path.parent / "SaveFile1.ini"
        initial = Path(__file__).with_name("SaveFile1.ini").read_bytes()
        if save.read_bytes() != initial:
            raise RuntimeError("Запусти отдельную копию игры с SaveFile1.ini из baselines.")
        outside = env.unwrapped.telemetry.read().room != TUTORIAL_ROOM
    except BaseException:
        env.close()
        raise

    def restore_save():
        if save.read_bytes() != initial:
            save.write_bytes(initial)

    wrapped = PixelBoshy(env, wait_for_tutorial=True, restore_save=restore_save)
    wrapped.left_tutorial = outside
    return wrapped
