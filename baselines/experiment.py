"""Train and evaluate DQN and RecoveryNet21 in Boshy."""

import argparse
import csv
import json
from itertools import cycle
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

from .evaluate import evaluate, model_from_checkpoint
from .macro_actions import MacroBoshy
from .pixel_env import make_env
from .recordings import training_gif
from .train import Config, METHODS, capture, train


BUDGET = 384
LANDINGS = (72, 73, 74, 75)
CHECKPOINTS = (64, 192, BUDGET)


def method_name(method):
    return "DQN" if method == "dqn" else "RecoveryNet21"


def actions_from(setup):
    return json.loads((setup / "macros.json").read_text(encoding="utf-8"))["actions"]


class TrainingEnv(MacroBoshy):
    def __init__(self, env, actions):
        super().__init__(env, actions)
        self.starts = cycle(LANDINGS)

    def reset(self, *, seed=None, options=None):
        if not hasattr(self.env, "reset_at"):
            return super().reset(seed=seed, options=options)
        obs, info = self.env.reset_at(next(self.starts), seed=seed)
        self.frames.clear()
        self.frames.extend(obs[:-1])
        return obs, info


def train_online(env, method, seed, setup, output, steps=BUDGET):
    actions = actions_from(setup)
    macro = TrainingEnv(env, actions)
    config = Config(total_steps=steps, learning_starts=16, train_every=1,
                    eps_start=.05, eps_final=.02, eps_decay=64, lr=8e-7,
                    gamma=.999 ** len(actions[0]), n_step=6, prefill_updates=0,
                    checkpoint_every=64, eval_episodes=len(LANDINGS))
    output.mkdir(parents=True, exist_ok=True)
    frames, numbers = [], []
    live = output / "live.png"
    pending = output / "live-next.png"
    with (output / "progress.csv").open("w", newline="", buffering=1) as file:
        writer = csv.writer(file)
        writer.writerow(("step", "episode", "return", "max_x", "complete"))

        def monitor(step, episode, reward, max_x, done):
            if step % 4 and not done and step != 1 and step != steps:
                return
            frame = capture(macro)
            frames.append(frame)
            numbers.append(step)
            Image.fromarray(frame).save(pending)
            pending.replace(live)
            writer.writerow((step, episode, round(reward, 6), max_x, int(done)))
            if step % 16 == 0 or done or step == steps:
                print(f"{method} step={step}/{steps} episode={episode} "
                      f"reward={reward:.3f} max_x={max_x}", flush=True)

        train(macro, method, seed, output, config,
              demonstrations=sorted((setup / "demos").glob("*.npz")),
              initial_checkpoint=setup / "checkpoint.pt", monitor=monitor,
              evaluate_final=False)
    recording = output / "training_frames.npz"
    np.savez_compressed(recording, frames=np.stack(frames), steps=numbers)
    training_gif(recording, output / "training.gif", method_name(method))


def finish_frame(env):
    game = env.unwrapped.game
    game.resume()
    try:
        time.sleep(1.8)
    finally:
        game.pause()
    return np.asarray(Image.fromarray(game.screenshot()).resize((240, 180), Image.Resampling.BILINEAR))


def assess(env, method, setup, checkpoint, output):
    torch.set_num_threads(1)
    actions = actions_from(setup)
    model = model_from_checkpoint(checkpoint, actions, method)
    if hasattr(env, "reset_at"):
        starts = [(None, frame) for frame in LANDINGS]
        evaluate(env, lambda start: env.reset_at(start[1]), model, actions, output, starts,
                 stride=4, final_frame=finish_frame)
    else:
        macro = MacroBoshy(env, actions)
        evaluate(env, lambda _: macro.reset(), model, actions, output, [(None,)] * len(LANDINGS), stride=4)


def open_game():
    if sys.platform.startswith("linux"):
        from .wine_env import make_wine_env
        return make_wine_env(Path(__file__).resolve().parents[1] / "assets" / "game")
    print("Переключись в окно Boshy. Старт через 5 с.", flush=True)
    time.sleep(5)
    return make_env()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--setup", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    setup = args.setup or args.output / "initial"
    if args.setup is None and not args.evaluate:
        demos = Path(__file__).parent / "demonstrations" / "macro_actions"
        subprocess.run([sys.executable, "-u", "-m", "baselines.pretrain_macros", str(setup),
                        "--method", args.method, "--seed", str(args.seed),
                        "--validation", str(demos / "validation.npz"),
                        "--demos", *map(str, sorted(demos.glob("route-*.npz")))], check=True)
    training = args.output / "train"
    if not args.evaluate:
        env = open_game()
        try:
            train_online(env, args.method, args.seed, setup, training)
        finally:
            env.close()
            env.restore_save()
    for step in CHECKPOINTS:
        print(f"{method_name(args.method)} · проверка после {step} шагов", flush=True)
        env = open_game()
        try:
            checkpoint = training / f"checkpoint_{step:06d}.pt"
            assess(env, args.method, setup, checkpoint, args.output / str(step))
        finally:
            env.close()
            env.restore_save()


if __name__ == "__main__":
    main()
