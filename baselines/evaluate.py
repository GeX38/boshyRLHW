"""Run the greedy policy from each tutorial start."""

from collections import deque
import csv
from hashlib import sha256

import numpy as np
import torch

from .model import LaneQ
from .pixel_env import FRAME_STACK
from .train import capture, device


EVAL_FIELDS = (
    "episode", "start_x", "steps", "return", "success", "end", "max_x",
)
TRACE_FIELDS = ("episode", "step", "action", "source", "room", "x", "y", "game_frame")


@torch.inference_mode()
def evaluate(env, reset, model, actions, output, starts, *, stride=12, final_frame=None):
    output.mkdir(parents=True, exist_ok=True)
    dev = next(model.parameters()).device
    model.eval()
    clips = {}
    with (output / "evaluation.csv").open("w", newline="", buffering=1) as result_file, (
        output / "trace.csv"
    ).open("w", newline="", buffering=1) as trace_file, (
        output / "starts.csv"
    ).open("w", newline="", buffering=1) as start_file:
        results, trace, initial = map(csv.writer, (result_file, trace_file, start_file))
        results.writerow(EVAL_FIELDS)
        trace.writerow(TRACE_FIELDS)
        initial.writerow(("episode", "seed", "spawn_x", "room", "x", "y", "frame", "pixel_sha256"))

        for ep, start in enumerate(starts, 1):
            obs, info = reset(start)
            start_x = info["x"]
            initial.writerow((ep, start[0], info["spawn_x"], info["room"], start_x, info["y"],
                              info["game_frame"], sha256(obs.tobytes()).hexdigest()))
            trace.writerow((ep, 0, "", "", info["room"], start_x, info["y"], info["game_frame"]))
            print(f"episode={ep} start={start_x}:{info['y']} frame={info['game_frame']}", flush=True)
            history = deque(obs[:-1], maxlen=FRAME_STACK)
            steps = 0
            score, max_x = 0.0, start_x
            terminated = truncated = False
            frames, numbers = [], []

            while not (terminated or truncated):
                state = np.stack((*history, obs[-1]))
                values = model(torch.as_tensor(state[None], device=dev))[0].cpu().numpy()
                for command in actions[int(values.argmax())]:
                    if steps % stride == 0:
                        frames.append(capture(env))
                        numbers.append(steps)
                    obs, reward, terminated, truncated, info = env.step(command)
                    steps += 1
                    score += reward
                    if info["x"] is not None:
                        max_x = max(max_x, info["x"])
                    trace.writerow((ep, steps, command, "policy", info["room"],
                                    info["x"], info["y"], info["game_frame"]))
                    if steps % 200 == 0:
                        print(f"episode={ep} steps={steps} max_x={max_x}", flush=True)
                    if terminated or truncated:
                        break
                history.append(obs[-2])

            success = info["is_success"]
            end = "goal" if success else "death" if terminated else "other_room" if info["out_of_scope"] else "limit"
            results.writerow((ep, start_x, steps, round(score, 6), int(success), end, max_x))
            print(f"episode={ep} end={end} steps={steps} max_x={max_x}", flush=True)
            frames.append(final_frame(env) if success and final_frame else capture(env))
            numbers.append(steps)
            clips[f"frames_{ep}"] = np.stack(frames)
            clips[f"steps_{ep}"] = np.asarray(numbers)
    np.savez_compressed(output / "episodes.npz", **clips)


def model_from_checkpoint(checkpoint, actions, method):
    dev = device()
    model = LaneQ(dueling=method == "recovery", n_actions=len(actions)).to(dev)
    model.load_state_dict(torch.load(checkpoint, map_location=dev, weights_only=True))
    return model
