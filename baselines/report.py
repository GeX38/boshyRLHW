"""Training curves and greedy tutorial runs."""

import csv
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import mkdtemp
import time

from IPython.display import Image, Markdown, clear_output, display
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


FOLDER = Path(__file__).resolve().parent
NAMES = {"dqn": "DQN", "recovery": "RecoveryNet21"}
COLORS = {"dqn": "#225da8", "recovery": "#7941ad"}


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def watch(method):
    runs = FOLDER / "runs" / "tutorial"
    runs.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=method + "-", dir=runs))
    log = output / "run.log"
    frame = output / "train" / "live.png"
    command = [sys.executable, "-X", "utf8", "-u", "-m", "baselines.experiment", method,
               "--output", str(output)]
    with log.open("w", encoding="utf-8") as file:
        with subprocess.Popen(command, cwd=FOLDER.parent, stdout=file, stderr=subprocess.STDOUT) as proc:
            try:
                while proc.poll() is None:
                    clear_output(wait=True)
                    print(NAMES[method], flush=True)
                    print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-4:]))
                    if frame.exists() and not (output / "train" / "checkpoint.pt").exists():
                        display(Image(filename=frame, width=400))
                    time.sleep(1)
            finally:
                if proc.poll() is None:
                    proc.terminate()
        if proc.returncode:
            raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-1500:])
    clear_output(wait=True)
    return output


def plot(method, training, progress, checks):
    color = COLORS[method]
    fig = plt.figure(figsize=(10, 4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1])
    ax = fig.add_subplot(grid[0, 0])
    path = fig.add_subplot(grid[1, 0], sharex=ax)
    test = fig.add_subplot(grid[:, 1])
    steps = [int(row["step"]) for row in training]
    returns = [float(row["return"]) for row in training]
    ax.plot(steps, returns, "o-", lw=1.7, ms=7, color=color, markeredgecolor="white")
    ax.set_title("Обучение", pad=12)
    ax.set_ylabel("Награда\nза эпизод")
    ax.tick_params(labelbottom=False)
    for x, y in zip(steps, returns):
        label = f"{y:g}".replace(".", ",")
        ax.annotate(label, (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=9, color=color)
    ax.set_xticks([0, *checks])
    ax.set_xlim(0, max(max(checks), int(progress[-1]["step"])) + 18)
    ax.set_ylim(-15, 140 if max(returns) > 0 else 4)
    for episode in dict.fromkeys(row["episode"] for row in progress):
        rows = [row for row in progress if row["episode"] == episode]
        path.plot([int(row["step"]) for row in rows], [int(row["max_x"]) for row in rows],
                  lw=1.7, color=color)
    path.set_xlabel("Шаг обучения")
    path.set_ylabel("Максимум x\nв эпизоде")
    path.set_yticks([0, 2000, 3770], ["0", "2000", "Портал"])
    path.set_ylim(0, 4000)
    for axis in (ax, path):
        axis.grid(axis="y", color="#e1e6ed")
        axis.spines[["top", "right"]].set_visible(False)

    starts = next(iter(checks.values()))
    test.set_title("Проверка без случайных действий", pad=12)
    test.set_xticks(range(len(starts)), [row["start_x"] for row in starts])
    test.set_yticks(range(len(checks)), list(checks))
    test.set_xlim(-.5, len(starts) - .5)
    test.set_ylim(len(checks) - .5, -.5)
    test.set_xlabel("Стартовая координата x")
    test.set_ylabel("Шаг обучения")
    test.tick_params(length=0)
    test.spines[:].set_visible(False)
    for i, rows in enumerate(checks.values()):
        for j, row in enumerate(rows):
            win = int(row["success"])
            test.add_patch(Rectangle((j - .48, i - .47), .96, .94,
                                     facecolor="#147451" if win else "#eaf0f6"))
            end = {"goal": "Мир 1", "death": "Гибель", "limit": "Лимит", "other_room": "Выход"}
            result = commands(row["steps"]) if win else f'x = {row["max_x"]}'
            test.text(j, i, end[row["end"]] + "\n" + result, ha="center", va="center",
                      fontsize=9, color="white" if win else "#293d52", linespacing=1.5)
    plt.show()
    plt.close(fig)


def run(method, train=False):
    folder = watch(method) if train else FOLDER / "results" / "tutorial" / method
    training = read(folder / "train" / "training.csv")
    steps = sorted(int(p.name) for p in folder.iterdir() if p.is_dir() and p.name.isdigit())
    checks = {step: read(folder / str(step) / "evaluation.csv") for step in steps}
    plot(method, training, read(folder / "train" / "progress.csv"), checks)
    table = ["| Шаг обучения | Проходы | Средняя награда при проверке |", "| ---: | ---: | ---: |"]
    for step, rows in checks.items():
        wins = sum(int(row["success"]) for row in rows)
        score = mean(float(row["return"]) for row in rows)
        table.append(f"| {step} | {wins} из {len(rows)} | {number(score)} |")
    display(Markdown("\n".join(table)))
    return [dict(row, method=method, step=step, folder=folder)
            for step, rows in checks.items() for row in rows]


def number(score):
    return f"{score:.3f}".replace(".", ",")


def commands(steps):
    count = int(steps)
    forms = {1: "команда", 2: "команды", 3: "команды", 4: "команды"}
    noun = "команд" if 11 <= count % 100 <= 14 else forms.get(count % 10, "команд")
    return f"{count} {noun}"


def best_attempt(*runs):
    attempts = [row for run in runs for row in run]
    best = max(attempts, key=lambda row: (int(row["success"]), float(row["return"]), int(row["max_x"])))
    folder = best["folder"] / str(best["step"])
    path = folder / f'episode-{best["episode"]}.gif'
    if not path.is_file():
        from_recording(best, folder, path)
    name = NAMES[best["method"]]
    score = number(float(best["return"]))
    display(Markdown(f'**{name}** · шаг обучения {best["step"]} · старт x = {best["start_x"]} · '
                     f'{commands(best["steps"])} · награда {score}'))
    display(Image(filename=path, format="gif", width=480))


def from_recording(row, folder, path):
    import numpy as np
    from PIL import Image as Frame, ImageDraw, ImageFont

    trace = [r for r in read(folder / "trace.csv") if r["episode"] == row["episode"]]
    if int(trace[-1]["step"]) != int(row["steps"]) or (trace[-1]["room"] == "3") != bool(int(row["success"])):
        raise ValueError("Запись и результат эпизода не совпадают.")
    with np.load(folder / "episodes.npz") as data:
        images = data[f'frames_{row["episode"]}']
        steps = data[f'steps_{row["episode"]}']
    frames = []
    for image, step in zip(images, steps):
        frame = Frame.new("RGB", (240, 202), "#142033")
        frame.paste(Frame.fromarray(image), (0, 22))
        draw = ImageDraw.Draw(frame)
        draw.text((6, 4), NAMES[row["method"]], fill="white")
        draw.text((234, 4), f'{step} / {row["steps"]}', fill="white", anchor="ra")
        if trace[step]["room"] == "3":
            draw.text((120, 4), "World 1", fill="#70e8b2", anchor="ma")
            if image.mean() < 5:
                draw.text((120, 82), "ROOM 36  >  3", font=ImageFont.load_default(size=17),
                          anchor="mm", fill="#70e8b2")
                draw.text((120, 110), f'Reward  {float(row["return"]):+.3f}',
                          anchor="mm", fill="white")
        frames.append(frame.quantize(colors=128))
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, disposal=2,
                   duration=[95] * (len(frames) - 1) + [1800])


def first_reload(row):
    trace = read(row["folder"] / str(row["step"]) / "trace.csv")
    return next((int(r["x"]) for r in trace if r["episode"] == row["episode"]
                 and r["action"] == "10" and r["x"]), None)


def compare(dqn, recovery):
    final = max(row["step"] for row in dqn)
    d, r = [[row for row in run if row["step"] == final] for run in (dqn, recovery)]
    left, right = [sum(int(row["success"]) for row in rows) for rows in (d, r)]
    text = (f"**Проходы после {final} шагов** · DQN {left}/{len(d)} · "
            f"RecoveryNet21 {right}/{len(r)}\n\n")
    if left == right:
        text += "По числу проходов преимущества у RecoveryNet21 нет."
    else:
        leader = "RecoveryNet21" if right > left else "DQN"
        text += f"В этой серии чаще проходил агент {leader}."
    for a, b in zip(d, r):
        if a["start_x"] != b["start_x"] or a["success"] == b["success"]:
            continue
        x, y = first_reload(a), first_reload(b)
        if x is not None and y is not None and x < 100 and y > 2600:
            text += (f' При старте с x = {a["start_x"]} после первого нажатия R в Shooting '
                     f'DQN вернулся в начало (x = {x}), а RecoveryNet21 продолжила с места сохранения (x = {y}).')
            break
    text += " Четырёх стартов недостаточно для вывода об устойчивом преимуществе."
    display(Markdown(text))
