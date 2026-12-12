"""Frame-based reload for a paused game backend."""

import time

from boshy_env.memory import MemoryReadError


class FrameSyncedReload:
    def perform_action(self, left, right, jump, shoot, reload, duration):
        if not (self.fixed and reload):
            return super().perform_action(left, right, jump, shoot, reload, duration)

        cfg = self.config
        command = (left, right, jump, shoot, reload)
        keys = (cfg.left_key, cfg.right_key, cfg.jump_key, cfg.shoot_key, cfg.load_save_key)
        desired = {key for enabled, key in zip(command, keys) if enabled}
        self._check_focus()
        before = self.reader.read()
        for key in sorted(self.pressed_keys - desired):
            self.key_up(key)
        for key in sorted(desired - self.pressed_keys):
            self.key_down(key)

        deadline = time.perf_counter() + .30
        observed = False
        result = before
        self.resume()
        try:
            while time.perf_counter() < deadline:
                try:
                    result = self.reader.read()
                except MemoryReadError:
                    time.sleep(.0005)
                    continue
                if result.room != before.room:
                    break
                if (result.frame is not None and before.frame is not None
                        and result.frame < before.frame):
                    if not observed:
                        self.key_up(cfg.load_save_key)
                        observed = True
                    if result.frame >= 3 and not result.dead:
                        break
                time.sleep(.0005)
        finally:
            if cfg.load_save_key in self.pressed_keys:
                self.key_up(cfg.load_save_key)
            self.pause()
        self.last_reload = (before.frame, result.frame, observed)
