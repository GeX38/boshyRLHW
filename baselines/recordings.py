from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def training_gif(path: Path, output: Path, label):
    frames = []
    with np.load(path, allow_pickle=False) as recording:
        images, steps = recording["frames"], recording["steps"]
        indices = sorted(set(range(0, len(steps), 3)) | {len(steps) - 1})
        for i in indices:
            sheet = Image.new("RGB", (240, 202), "#121a25")
            sheet.paste(Image.fromarray(images[i]), (0, 22))
            ImageDraw.Draw(sheet).text((8, 4), f"{label}  |  training step {steps[i]}",
                                       fill="#f2f6fc")
            frames.append(sheet.quantize(colors=64))
    frames[0].save(output, save_all=True, append_images=frames[1:], loop=0, disposal=2,
                   duration=[190] * (len(frames) - 1) + [1000])
