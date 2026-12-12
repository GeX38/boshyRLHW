"""Train DQN and RecoveryNet on Boshy frames."""

import argparse
from collections import deque
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .model import LaneQ
from .pixel_env import ACTIONS, FRAME_STACK, make_env
from .replay import NStep, Replay


METHODS = ("dqn", "recovery")
EPISODE_COLUMNS = ("step", "episode", "length", "return", "success", "end", "max_x")
EXPLORATION_PRIOR = np.array((1, 1, 8, 1, 1, 6, 0.5, 1, 1, 0.04, 0.08), dtype=np.float64)
EXPLORATION_PRIOR /= EXPLORATION_PRIOR.sum()


@dataclass(frozen=True)
class Config:
    total_steps: int = 12000
    learning_starts: int = 500
    eps_decay: int = 9000
    eps_start: float = 0.45
    eps_final: float = 0.08
    prior_mix: float = 0.99
    capacity: int = 20000
    batch: int = 64
    train_every: int = 2
    target_updates: int = 175
    gamma: float = 0.999
    lr: float = 2e-4
    n_step: int = 12
    reward_scale: float = 0.02
    progress_weight: float = 0.0
    alpha: float = 0.6
    prefill_updates: int = 6000
    checkpoint_every: int = 3000
    eval_episodes: int = 3
    eval_seed: int = 100_000


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def greedy(model, obs, dev):
    return int(model(torch.as_tensor(obs[None], device=dev)).argmax(1).item())


def update(model, target, optimizer, transitions, dev, weights=None):
    states, actions, returns, next_states, discounts = [
        torch.as_tensor(np.stack(col), device=dev) for col in zip(*transitions)
    ]
    with torch.no_grad():
        next_values = target(next_states)
        if weights is None:
            bootstrap = next_values.max(dim=1).values
        else:
            best = model(next_states).argmax(dim=1, keepdim=True)
            bootstrap = next_values.gather(1, best).squeeze(1)
        expected = returns.float() + discounts.float() * bootstrap
    current = model(states).gather(1, actions.long()[:, None]).squeeze(1)
    losses = F.smooth_l1_loss(current, expected, reduction="none")
    if weights is not None:
        losses = losses * torch.as_tensor(weights, device=dev)
    optimizer.zero_grad(set_to_none=True)
    losses.mean().backward()
    nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    return (expected - current).detach()


def episode_row(step, episode, length, total, info, max_x, terminated):
    success = info["is_success"]
    end = "goal" if success else "death" if terminated else "other_room" if info["out_of_scope"] else "limit"
    return step, episode, length, round(total, 6), int(success), end, max_x


def capture(env):
    return np.asarray(Image.fromarray(env.render()).resize((240, 180), Image.Resampling.BILINEAR))


def potential(info):
    if info["x"] is None:
        return 0.0
    return info["x"] + 0.6 * max(0, 447 - info["y"])


def prefill(paths, nstep, append, reward_scale):
    count = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as example:
            frames = example["frames"]
            actions, rewards, flags = (example[key] for key in ("actions", "rewards", "flags"))
        if not len(actions) or len(frames) != len(actions) + 1 or len(actions) != len(rewards) or len(flags) != len(actions):
            raise ValueError(f"Неполная траектория {path}")
        if not flags[-1].any() or flags[:-1].any():
            raise ValueError(f"Некорректная граница эпизода в {path}")
        history = np.repeat(frames[0, 0][None], FRAME_STACK, axis=0)
        obs = np.concatenate((history, frames[0, 1][None]))
        for frame, action, reward, (terminated, truncated) in zip(frames[1:], actions, rewards, flags):
            history = np.concatenate((history[1:], frame[0][None]))
            successor = np.concatenate((history, frame[1][None]))
            for transition in nstep.push(obs, action, reward * reward_scale, successor,
                                         terminated, truncated):
                append(transition)
                count += 1
            obs = successor
    return count


@torch.inference_mode()
def evaluate(env, model, config, output, dev):
    model.eval()
    clips = {}
    with (output / "evaluation.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(EPISODE_COLUMNS)
        for episode in range(1, config.eval_episodes + 1):
            obs, info = env.reset(seed=config.eval_seed + episode - 1)
            total, max_x, length = 0.0, info["x"], 0
            frames, steps = [], []
            done = False
            while not done:
                if episode <= 2 and length % 4 == 0:
                    frames.append(capture(env))
                    steps.append(length)
                obs, reward, terminated, truncated, info = env.step(greedy(model, obs, dev))
                done = terminated or truncated
                total += reward
                length += 1
                if info["x"] is not None:
                    max_x = max(max_x, info["x"])
            writer.writerow(episode_row(config.total_steps, episode, length, total, info, max_x, terminated))
            file.flush()
            if frames:
                frames.append(capture(env))
                steps.append(length)
                clips[f"frames_{episode}"] = np.stack(frames)
                clips[f"steps_{episode}"] = np.asarray(steps)
        np.savez_compressed(output / "episodes.npz", **clips)


def train(env, method, seed, output, config=Config(), *, demonstrations=(),
          initial_checkpoint=None, monitor=None, evaluate_final=True):
    if method not in METHODS:
        raise ValueError(f"Неизвестный алгоритм {method}")
    if min(config.total_steps, config.eps_decay, config.batch, config.train_every,
           config.target_updates, config.n_step, config.eval_episodes) < 1 or config.capacity < config.batch:
        raise ValueError("Некорректные параметры обучения")
    started = time.monotonic()
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dev = device()
    prioritized = method == "recovery"
    action_count = int(getattr(getattr(env, "action_space", None), "n", len(ACTIONS)))
    default_prior = EXPLORATION_PRIOR if action_count == len(EXPLORATION_PRIOR) else None
    exploration_prior = getattr(env, "exploration_prior", default_prior)
    model = LaneQ(dueling=prioritized, n_actions=action_count).to(dev)
    if initial_checkpoint is not None:
        model.load_state_dict(torch.load(initial_checkpoint, map_location=dev, weights_only=True))
    target = LaneQ(dueling=prioritized, n_actions=action_count).to(dev).eval()
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-5)
    exploration = np.random.default_rng(seed)
    if prioritized:
        replay = Replay(config.capacity, action_count, np.random.default_rng(seed + 1), config.alpha)
        append = replay.add
    else:
        replay = deque(maxlen=config.capacity)
        append = replay.append
    nstep = NStep(config.n_step if prioritized else 1, config.gamma)
    if config.progress_weight and demonstrations:
        raise ValueError("Траектории разогрева должны содержать ту же обучающую награду.")
    demonstration_steps = prefill(demonstrations, nstep, append, config.reward_scale)
    updates = 0

    def optimize(step):
        nonlocal updates
        if prioritized:
            samples, idx, weights = replay.sample(config.batch, 0.4 + 0.6 * step / config.total_steps)
            td = update(model, target, optimizer, samples, dev, weights)
            replay.update(idx, td.cpu().numpy())
        else:
            update(model, target, optimizer, random.sample(replay, config.batch), dev)
        updates += 1
        if updates % config.target_updates == 0:
            target.load_state_dict(model.state_dict())

    if demonstration_steps:
        if len(replay) < config.batch:
            raise ValueError("В демонстрациях недостаточно переходов для батча")
        print(f"{method} seed={seed} demonstration_steps={demonstration_steps}", flush=True)
        for _ in range(config.prefill_updates):
            optimize(0)
        output.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), output / "checkpoint_prefill.pt")
    obs, info = env.reset(seed=seed)
    output.mkdir(parents=True, exist_ok=True)
    settings = asdict(config) | {"method": method, "seed": seed, "device": str(dev),
                                 "n_step": nstep.n,
                                 "demonstration_steps": demonstration_steps,
                                 "checkpoint": [info["x"], info["y"]]}
    if initial_checkpoint is not None:
        settings["initial_checkpoint"] = str(initial_checkpoint)
    (output / "config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"{method} seed={seed} checkpoint={settings['checkpoint']} device={dev}", flush=True)
    total, max_x, length, episode = 0.0, info["x"], 0, 1
    previous_potential = potential(info)
    with (output / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(EPISODE_COLUMNS)
        for step in range(1, config.total_steps + 1):
            epsilon = max(config.eps_final, config.eps_start
                          - (config.eps_start - config.eps_final) * (step - 1) / config.eps_decay)
            if exploration.random() < epsilon:
                weights = exploration_prior if exploration.random() < config.prior_mix else None
                action = int(exploration.choice(action_count, p=weights))
            else:
                action = greedy(model, obs, dev)
            next_obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            length += 1
            if info["x"] is not None:
                max_x = max(max_x, info["x"])
            next_potential = 0.0 if terminated else potential(info)
            shaped = reward + config.progress_weight * (config.gamma * next_potential - previous_potential)
            previous_potential = next_potential
            for transition in nstep.push(obs, action, shaped * config.reward_scale, next_obs,
                                         terminated, truncated):
                append(transition)
            obs = next_obs
            done = terminated or truncated
            if done:
                writer.writerow(episode_row(step, episode, length, total, info, max_x, terminated))
                file.flush()
                episode += 1
            if step >= config.learning_starts and step % config.train_every == 0 and len(replay) >= config.batch:
                optimize(step)
            if config.checkpoint_every and step % config.checkpoint_every == 0:
                torch.save(model.state_dict(), output / f"checkpoint_{step:06d}.pt")
            if monitor is not None:
                monitor(step, episode - int(done), total, max_x, done)
            if step % 500 == 0 or step == config.total_steps:
                elapsed = time.monotonic() - started
                print(f"{method} seed={seed} step={step} episodes={episode - 1} updates={updates} elapsed={elapsed:.1f}s",
                      flush=True)
            if done and step < config.total_steps:
                obs, info = env.reset()
                total, max_x, length = 0.0, info["x"], 0
                previous_potential = potential(info)
    torch.save(model.state_dict(), output / "checkpoint.pt")
    if evaluate_final:
        evaluate(env, model, config, output, dev)


def run(method, seed, output, config=Config(), *, focus_delay=5, demonstrations=(), initial_checkpoint=None):
    if focus_delay:
        print(f"Переключись в окно Boshy. Старт через {focus_delay} с.", flush=True)
        time.sleep(focus_delay)
    env = make_env()
    try:
        train(env, method, seed, output, config, demonstrations=demonstrations,
              initial_checkpoint=initial_checkpoint)
    finally:
        try:
            env.close()
        finally:
            env.restore_save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--total-steps", type=int, default=Config.total_steps)
    parser.add_argument("--n-step", type=int, default=Config.n_step)
    parser.add_argument("--progress-weight", type=float, default=Config.progress_weight)
    parser.add_argument("--eps-start", type=float, default=Config.eps_start)
    parser.add_argument("--demonstrations", type=Path, nargs="*", default=())
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--focus-delay", type=int, default=5)
    args = parser.parse_args()
    output = args.output or Path("baselines/runs") / args.method / f"s{args.seed}"
    config = Config(total_steps=args.total_steps, n_step=args.n_step,
                    progress_weight=args.progress_weight, eps_start=args.eps_start)
    run(args.method, args.seed, output, config, focus_delay=args.focus_delay,
        demonstrations=args.demonstrations, initial_checkpoint=args.initial_checkpoint)


if __name__ == "__main__":
    main()
