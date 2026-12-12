"""Run Boshy under Wine on a dedicated 1024×768×24 Xvfb display."""

from contextlib import ExitStack
import ctypes as C
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
from Xlib import X, XK, display, error
from Xlib.ext import xtest
from Xlib.support import unix_connect

from boshy_env import BoshyConfig, BoshyEnv
from boshy_env.controls import HeldControlsMixin
from boshy_env.memory import BoshyMemoryReader, MemoryReadError, TUTORIAL_ROOM
from .pixel_env import PixelBoshy
from .reload_timing import FrameSyncedReload


SAVE = Path(__file__).with_name("SaveFile1.ini")
TICKS = 4


class WineMemory(BoshyMemoryReader):
    def __init__(self, pid, exe):
        self.pid, self.exe_path = pid, exe
        for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
            if line.endswith(f"/{exe.name}") and line.split()[2] == "00000000":
                self.base = int(line.split("-", 1)[0], 16)
                break
        else:
            raise MemoryReadError("Модуль игры ещё не загружен.")
        self.memory = os.open(f"/proc/{pid}/mem", os.O_RDONLY)

    def _read(self, address, size):
        try:
            data = os.pread(self.memory, size, address)
        except OSError as exc:
            raise MemoryReadError(f"Ошибка чтения по адресу {address:#x}") from exc
        if len(data) != size:
            raise MemoryReadError(f"Неполные данные по адресу {address:#x}")
        return data

    def close(self):
        os.close(self.memory)


class XImage(C.Structure):
    _fields_ = [("width", C.c_int), ("height", C.c_int), ("xoffset", C.c_int),
                ("format", C.c_int), ("data", C.c_void_p)]


x11 = C.CDLL("libX11.so.6")
x11.XOpenDisplay.argtypes = [C.c_char_p]
x11.XOpenDisplay.restype = C.c_void_p
x11.XGetImage.argtypes = [C.c_void_p, C.c_ulong, C.c_int, C.c_int,
                          C.c_uint, C.c_uint, C.c_ulong, C.c_int]
x11.XGetImage.restype = C.POINTER(XImage)
x11.XDestroyImage.argtypes = [C.POINTER(XImage)]
x11.XCloseDisplay.argtypes = [C.c_void_p]


def open_display():
    try:
        return display.Display()
    except (error.DisplayConnectionError, error.XauthError):
        # WSL exposes Xvfb through an abstract Unix socket.
        def local_socket(*args):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(f"\0/tmp/.X11-unix/X{args[-1]}")
            return sock

        get_auth = unix_connect.get_auth

        def local_auth(*args):
            try:
                return get_auth(*args)
            except error.XauthError:
                return b"", b""

        with (
            patch.object(unix_connect, "get_socket", local_socket),
            patch.object(unix_connect, "get_auth", local_auth),
        ):
            return display.Display()


def find_window(parent, title):
    for window in parent.query_tree().children:
        try:
            if (title in str(window.get_wm_name()) and window.get_attributes().map_state == X.IsViewable
                    and window.get_geometry().width >= 600):
                return window
            child = find_window(window, title)
            if child is not None:
                return child
        except error.BadWindow:
            continue


class ClockedGame(FrameSyncedReload, HeldControlsMixin):
    def __init__(self, config, process, reader, screen, window):
        self.config, self.process, self.reader = config, process, reader
        self.screen, self.window = screen, window
        self.root = screen.screen().root
        self.pressed_keys = set()
        self.fixed = self.stopped = False
        self.box = None
        self.ticks = TICKS
        self.keys = {name.lower(): screen.keysym_to_keycode(XK.string_to_keysym(name))
                     for name in ("Left", "Right", "Return", "z", "x", "r")}
        window.configure(x=0, y=0, width=640, height=480)
        window.set_input_focus(X.RevertToParent, X.CurrentTime)
        self.root.warp_pointer(920, 710)
        screen.sync()
        self.capture = x11.XOpenDisplay(None)
        if not self.capture:
            raise RuntimeError("Не удалось открыть экран Xvfb.")

    def _check_focus(self):
        if self.process.poll() is not None:
            raise RuntimeError("Игра завершилась.")

    def key_down(self, key):
        if key not in self.pressed_keys:
            xtest.fake_input(self.screen, X.KeyPress, self.keys[key])
            self.pressed_keys.add(key)
            self.screen.sync()

    def key_up(self, key):
        if key in self.pressed_keys:
            xtest.fake_input(self.screen, X.KeyRelease, self.keys[key])
            self.pressed_keys.remove(key)
            self.screen.sync()

    def release_all(self):
        for key in sorted(self.pressed_keys):
            self.key_up(key)

    def pause(self):
        if not self.stopped:
            self.process.send_signal(signal.SIGSTOP)
            self.stopped = True

    def resume(self):
        if self.stopped:
            self.process.send_signal(signal.SIGCONT)
            self.stopped = False

    def perform_action(self, left, right, jump, shoot, reload, duration):
        if not self.fixed or reload:
            return super().perform_action(left, right, jump, shoot, reload, duration)
        super().perform_action(left, right, jump, shoot, reload, 0)
        before = self.reader.read()
        # During a portal transition the player object can disappear before the room changes.
        at_portal = before.x is not None and before.x > 3700
        self.resume()
        deadline = time.perf_counter() + (.65 if at_portal else 1.5)
        try:
            while time.perf_counter() < deadline:
                time.sleep(.001)
                try:
                    now = self.reader.read()
                except MemoryReadError:
                    continue
                if now.room != TUTORIAL_ROOM:
                    break
                if (now.frame is not None and before.frame is not None
                        and now.frame >= before.frame + self.ticks and not (at_portal and now.dead)):
                    break
        finally:
            self.pause()

    def screenshot(self):
        if not self.fixed or self.box is None:
            origin = self.root.translate_coords(self.window, 0, 0)
            size = self.window.get_geometry()
            x, y = origin.x, origin.y
            if ((size.width, size.height) != (640, 480)
                    or not (0 <= x <= 384 and 0 <= y <= 288)):
                raise RuntimeError("Окно игры не помещается в кадр 640 × 480.")
            self.box = (x, y, 640, 480)
        x, y, width, height = self.box
        raw = x11.XGetImage(self.capture, self.root.id, x, y, width, height, 0xffffffff, X.ZPixmap)
        if not raw:
            raise RuntimeError("Не удалось получить кадр Xvfb.")
        try:
            data = C.string_at(raw.contents.data, width * height * 4)
            return np.asarray(Image.frombytes("RGB", (width, height), data, "raw", "BGRX"))
        finally:
            x11.XDestroyImage(raw)

    def enter_tutorial(self):
        for i in range(60):
            self._check_focus()
            try:
                if self.reader.read().room == TUTORIAL_ROOM:
                    # Wine can resize the client again during the title screen.
                    self.window.configure(x=0, y=0, width=640, height=480)
                    self.screen.sync()
                    time.sleep(.35)
                    self.screenshot()
                    return
            except MemoryReadError:
                pass
            key = ("return", "z")[i % 2]
            self.key_down(key)
            time.sleep(.12)
            self.key_up(key)
            time.sleep(.8)
        raise RuntimeError("Не удалось открыть туториал.")

    def close(self):
        self.resume()
        self.release_all()
        x11.XCloseDisplay(self.capture)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class WinePixels(PixelBoshy):
    def __init__(self, directory, workspace):
        self.directory, self.workspace = directory, workspace
        super().__init__(self._launch(), restore_save=self._restore_save)

    def _restore_save(self):
        if self.directory.exists():
            (self.directory / SAVE.name).write_bytes(SAVE.read_bytes())

    def _launch(self):
        self._restore_save()
        config = BoshyConfig(game_exe=self.directory / BoshyConfig.game_exe.name)
        with ExitStack() as resources:
            screen = open_display()
            resources.callback(screen.close)
            if screen.screen().root_depth != 24:
                raise RuntimeError("Для захвата кадров нужен Xvfb с глубиной цвета 24 бита.")
            process = subprocess.Popen(["wine", str(config.game_exe)], cwd=self.directory,
                                       stdout=subprocess.DEVNULL)
            resources.callback(stop, process)
            deadline = time.monotonic() + 35
            while time.monotonic() < deadline and process.poll() is None:
                window = find_window(screen.screen().root, config.window_title)
                if window is not None:
                    break
                time.sleep(.15)
            else:
                raise RuntimeError("Окно игры не найдено.")
            reader = WineMemory(process.pid, config.game_exe)
            try:
                game = ClockedGame(config, process, reader, screen, window)
            except BaseException:
                reader.close()
                raise
            env = BoshyEnv(config, game=game, telemetry=reader, render_mode="rgb_array")
            resources.callback(env.close)
            game.enter_tutorial()
            self.session = resources.pop_all()
            return env

    def reset(self, *, seed=None, options=None):
        if not self.directory.exists():
            raise RuntimeError("Среда закрыта.")
        self.unwrapped.game.resume()
        self.unwrapped.game.fixed = False
        try:
            result = super().reset(seed=seed, options=options)
        except RuntimeError:
            self.session.close()
            self.env = self._launch()
            result = super().reset(seed=seed, options=options)
        self.unwrapped.game.fixed = True
        self.unwrapped.game.pause()
        return result

    def reset_at(self, frame, seed=None):
        if frame not in range(72, 76):
            raise ValueError("Выбери стартовый кадр от 72 до 75.")
        for _ in range(8):
            obs, info = self.reset(seed=seed)
            game = self.unwrapped.game
            try:
                while info["game_frame"] < frame:
                    game.ticks = TICKS if info["game_frame"] < 60 else 1
                    obs, _, done, truncated, info = self.step(0)
                    if done or truncated:
                        break
            finally:
                game.ticks = TICKS
            if (info["game_frame"], info["x"], info["y"]) == (frame, 42 + 2 * (frame - 72), 447):
                self.unwrapped.current_step = 0
                self.frames[:] = obs[-2]
                return np.concatenate((self.frames, obs[-1:])), info | {"spawn_x": 32, "step": 0}
        raise RuntimeError(f"Не удалось попасть в стартовый кадр {frame}.")

    def close(self):
        try:
            self.session.close()
        finally:
            self.workspace.cleanup()


def make_wine_env(directory):
    if not os.getenv("DISPLAY") or not os.getenv("WINEPREFIX"):
        raise RuntimeError("Укажи отдельные DISPLAY и WINEPREFIX для запуска игры.")
    exe = Path(directory) / BoshyConfig.game_exe.name
    if not exe.is_file():
        raise FileNotFoundError(exe)
    workspace = TemporaryDirectory(prefix="boshy-")
    try:
        game = shutil.copytree(directory, Path(workspace.name) / "game")
        return WinePixels(game, workspace)
    except BaseException:
        workspace.cleanup()
        raise
