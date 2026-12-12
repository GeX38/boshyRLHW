"""Fixed-length combinations of Boshy controls."""

from collections import deque

import gymnasium as gym
import numpy as np

from .pixel_env import ACTIONS, FRAME_STACK


class MacroBoshy(gym.Wrapper):
    def __init__(self, env, actions):
        super().__init__(env)
        self.actions = tuple(tuple(sequence) for sequence in actions)
        if not self.actions or not self.actions[0]:
            raise ValueError("Нужен непустой набор комбинаций.")
        size = len(self.actions[0])
        if any(len(sequence) != size or any(a not in range(len(ACTIONS)) for a in sequence)
               for sequence in self.actions):
            raise ValueError("Комбинации должны иметь одинаковую длину и допустимые команды.")
        self.action_space = gym.spaces.Discrete(len(self.actions))
        weights = np.array([10.0 if sequence == (2,) * size else 1.0
                            for sequence in self.actions])
        self.exploration_prior = weights / weights.sum()
        self.frames = deque(maxlen=FRAME_STACK)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if info["room"] != 36 or info["x"] != 32:
            raise RuntimeError(f"Неожиданная точка старта: {info}")
        settled = 0
        for _ in range(40):
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated or info["x"] is None or not (32 <= info["x"] <= 64):
                raise RuntimeError(f"Персонаж не остался в начале туториала: {info}")
            settled = settled + 1 if info["y"] == 447 else 0
            if settled >= 2:
                break
        else:
            raise RuntimeError(f"Персонаж не приземлился: {info}")
        self.unwrapped.current_step = 0
        self.frames.clear()
        self.frames.extend([obs[-2]] * FRAME_STACK)
        return np.stack((*self.frames, obs[-1])), info | {"spawn_x": 32, "step": 0}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Неизвестная комбинация: {action}")
        score = 0.0
        for command in self.actions[action]:
            obs, reward, terminated, truncated, info = self.env.step(command)
            score += reward
            if terminated or truncated:
                break
        self.frames.append(obs[-2])
        return np.stack((*self.frames, obs[-1])), score, terminated, truncated, info
