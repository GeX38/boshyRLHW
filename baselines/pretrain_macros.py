"""Initialize LaneQ on fixed-length sequences of tutorial actions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .model import LaneQ
from .pixel_env import ACTIONS, FRAME_STACK
from .train import METHODS, device


SIZE = 8


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in ("frames", "actions", "rewards", "flags", "positions")}


def subsequences(actions):
    padded = np.pad(actions, (0, SIZE - 1))
    return [tuple(int(a) for a in padded[i:i + SIZE]) for i in range(len(actions))]


def training_sample(routes, ids, dev, *, align=False):
    samples, labels, tags, aligned = [], [], [], []
    for route in routes:
        frames = route["frames"]
        keys = subsequences(route["actions"])
        offsets = np.arange(len(keys))
        history = np.maximum(offsets[:, None] - SIZE * np.arange(FRAME_STACK - 1, -1, -1)[None, :], 0)
        x, y = route["positions"][:-1].T
        # Remove repeated waiting labels on static platforms.
        future = route["positions"][np.minimum(offsets + SIZE, len(keys))]
        still = (future[:, 0] == x) & (future[:, 1] == y)
        idle = np.array([key == (0,) * SIZE for key in keys])
        keep = ~(idle & still & (x >= 1540) & (x <= 2050) & np.isin(y, (351, 239, 127, 223)))
        obs = np.concatenate((frames[history, 0], frames[:-1, 1][:, None]), axis=1)
        indices = np.flatnonzero(keep & (offsets % SIZE == 0)) if align else np.flatnonzero(keep)
        for jitter in ((-1, 0, 1) if align else (0,)):
            samples.append(obs[np.clip(indices + jitter, 0, len(obs) - 1)])
            labels.extend(ids.get(keys[i], -1) for i in indices)
            tags.extend(x[indices])
            aligned.extend((offsets[indices] % SIZE) == 0)
    inputs = []
    with torch.no_grad():
        for block in samples:
            for part in np.array_split(block, 8):
                if len(part):
                    inputs.append(LaneQ.pool_frames(torch.from_numpy(part).to(dev)))
    return (torch.cat(inputs), torch.as_tensor(labels, device=dev), np.asarray(tags),
            torch.as_tensor(aligned, device=dev))


def compact_demo(route, ids, path):
    frames = route["frames"]
    keys = subsequences(route["actions"])
    boundaries = np.arange(0, len(keys), SIZE, dtype=int)
    nxt = np.r_[boundaries[1:], len(keys)]
    macro_rewards = np.array([sum(route["rewards"][a:b]) for a, b in zip(boundaries, nxt)], np.float32)
    np.savez_compressed(path, frames=frames[np.r_[boundaries, len(keys)]],
                        actions=np.array([ids[keys[i]] for i in boundaries], dtype=np.uint16),
                        rewards=macro_rewards, flags=route["flags"][nxt - 1])


@torch.inference_mode()
def report(model, dataset, library):
    inp, actual, x, aligned = dataset
    pred = torch.cat([model.forward_pooled(block).argmax(1) for block in inp.split(96)])
    known = actual >= 0
    predicted = library[pred]
    target = library[actual.clamp(min=0)]
    flags = torch.from_numpy((x >= 1550) & (x < 2050)).to(inp.device)
    def summary(mask):
        return {
            "recognized": int(mask.sum()),
            "macro_matches": int(((actual == pred) & mask).sum()),
            "first_action_matches": int(((target[:, 0] == predicted[:, 0]) & mask).sum()),
        }
    return {"all": summary(known), "platforms": summary(known & flags),
            "aligned": summary(known & aligned), "total": int(len(actual))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--demos", nargs="+", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--method", choices=METHODS, default="recovery")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    dev = device()
    routes = [load(path) for path in args.demos]
    keys = {key for route in routes for key in subsequences(route["actions"])[::SIZE]}
    library = sorted(set(keys) | {(i,) * SIZE for i in range(len(ACTIONS))})
    ids = {macro: i for i, macro in enumerate(library)}
    data = training_sample(routes, ids, dev, align=True)
    validation = training_sample([load(args.validation)], ids, dev)
    feature, targets, _, aligned = data
    lib = torch.as_tensor(library, dtype=torch.long, device=dev)
    counts = torch.bincount(targets, minlength=len(library))
    weights = (1 + 1.5 * aligned.float()) / torch.sqrt(counts[targets].float())
    model = LaneQ(dueling=args.method == "recovery", n_actions=len(library)).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.updates, eta_min=3e-5)
    for step in range(1, args.updates + 1):
        pick = torch.multinomial(weights, 96, replacement=True)
        batch = feature[pick] + torch.randn_like(feature[pick]) * .006
        logits = model.forward_pooled(batch)
        labels = targets[pick]
        loss = F.cross_entropy(logits, labels, label_smoothing=.015)
        match = (lib[labels, None, :2] == lib[None, :, :2]).all(2)
        partial = torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~match, -torch.inf), 1)
        loss = loss + .2 * partial.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        optimizer.step()
        schedule.step()
        if step % 600 == 0 or step == args.updates:
            print(f"step={step} loss={loss.item():.4f}", flush=True)
    with torch.no_grad():
        heads = (model.wait, model.adv[-1])
        if model.value is not None:
            heads += (model.value[-1],)
        for head in heads:
            head.weight.mul_(0.18)
            head.bias.mul_(0.18)
    meta = {"size": SIZE, "method": args.method, "seed": args.seed, "aligned_training": True,
            "training": [str(p) for p in args.demos], "updates": args.updates,
            "validation": report(model, validation, lib), "actions": library}
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output / "checkpoint.pt")
    (args.output / "macros.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    out = args.output / "demos"
    out.mkdir(exist_ok=True)
    for index, route in enumerate(routes):
        compact_demo(route, ids, out / f"route-{index + 1}.npz")
    print(json.dumps({k: v for k, v in meta.items() if k != "actions"}), flush=True)


if __name__ == "__main__":
    main()
