"""Visible, ordinary Windows input. No hooks into osu!, drivers, or hidden input."""
from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
from dataclasses import dataclass
import math
import os
import time


@dataclass(frozen=True)
class Geometry:
    left: int
    top: int
    width: int
    height: int
    dx: float = 0
    dy: float = 0
    scale: float = 1

    def screen(self, x, y):
        if not all(math.isfinite(v) for v in (x, y, self.scale, self.dx, self.dy)):
            raise ValueError('Non-finite cursor position')
        s = min(self.width / 640, self.height / 480) * self.scale
        # Stable playfield is 8 osu!px below the window centre.
        px = self.left + self.width/2 + (x-256)*s + self.dx
        py = self.top + self.height/2 + (y-192+8)*s + self.dy
        return (round(min(self.left+self.width-1, max(self.left, px))),
                round(min(self.top+self.height-1, max(self.top, py))))


class WindowsInput:
    def __init__(self, dry_run=True):
        if os.name != 'nt':
            raise RuntimeError('Live input requires Windows')
        self.u = C.WinDLL('user32', use_last_error=True)
        self.u.GetForegroundWindow.restype = W.HWND
        self.u.GetClientRect.argtypes = [W.HWND, C.POINTER(W.RECT)]
        self.u.ClientToScreen.argtypes = [W.HWND, C.POINTER(W.POINT)]
        self.u.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
        self.u.GetAsyncKeyState.argtypes = [C.c_int]
        self.u.GetAsyncKeyState.restype = C.c_short
        self.u.VkKeyScanW.argtypes = [W.WCHAR]
        self.u.VkKeyScanW.restype = C.c_short
        self.u.SetCursorPos.argtypes = [C.c_int, C.c_int]
        self.u.SetProcessDpiAwarenessContext.argtypes = [C.c_void_p]
        self.u.SetProcessDpiAwarenessContext(C.c_void_p(-4))
        class Mouse(C.Structure):
            _fields_ = [('dx', W.LONG), ('dy', W.LONG), ('data', W.DWORD),
                        ('flags', W.DWORD), ('time', W.DWORD), ('extra', C.c_size_t)]
        class Keyboard(C.Structure):
            _fields_ = [('vk', W.WORD), ('scan', W.WORD), ('flags', W.DWORD),
                        ('time', W.DWORD), ('extra', C.c_size_t)]
        class Union(C.Union):
            _fields_ = [('mouse', Mouse), ('keyboard', Keyboard)]
        class Input(C.Structure):
            _anonymous_ = ('payload',)
            _fields_ = [('type', W.DWORD), ('payload', Union)]
        self.Input, self.Keyboard = Input, Keyboard
        self.u.SendInput.argtypes = [W.UINT, C.POINTER(Input), C.c_int]
        self.u.SendInput.restype = W.UINT
        self.dry_run = dry_run
        self.held = set()
        self._process_check = None

    def foreground(self):
        import psutil
        hwnd = self.u.GetForegroundWindow()
        if not hwnd:
            return None
        pid = W.DWORD()
        self.u.GetWindowThreadProcessId(hwnd, C.byref(pid))
        now = time.perf_counter()
        cached = self._process_check
        if cached is None or cached[:2] != (hwnd, pid.value) or now-cached[2] > 1:
            try:
                valid = psutil.Process(pid.value).name().lower() == 'osu!.exe'
            except psutil.Error:
                valid = False
            self._process_check = hwnd, pid.value, now, valid
        if not self._process_check[3]:
            return None
        r, point = W.RECT(), W.POINT()
        if not self.u.GetClientRect(hwnd, C.byref(r)) or not self.u.ClientToScreen(hwnd, C.byref(point)):
            return None
        if r.right < 320 or r.bottom < 240:
            return None
        return hwnd, Geometry(point.x, point.y, r.right, r.bottom)

    def down(self, vk):
        return bool(self.u.GetAsyncKeyState(vk) & 0x8000)

    def keycode(self, name):
        if len(name) != 1:
            raise ValueError(f'Unsupported gameplay key {name!r}; use two letter keys')
        vk = self.u.VkKeyScanW(name.lower())
        if vk == -1 or vk >> 8:
            raise ValueError(f'Key {name!r} needs a modifier')
        if (vk & 255) in (0x79, 0x7B, 0x1B):
            raise ValueError('Gameplay keys conflict with control hotkeys')
        return vk & 255

    def _send_key(self, vk, up):
        if self.dry_run:
            return
        event = self.Input(type=1)
        event.keyboard = self.Keyboard(vk, 0, 2 if up else 0, 0, 0)
        if self.u.SendInput(1, C.byref(event), C.sizeof(event)) != 1:
            raise OSError('Windows refused SendInput; check app privilege levels')

    def release(self):
        errors = []
        for vk in list(self.held):
            try:
                self._send_key(vk, True)
                self.held.discard(vk)
            except OSError as e:
                errors.append(e)
        if errors:
            raise errors[0]

    def apply(self, frame, geometry, keys, hwnd):
        # Check again immediately before injection, including emergency stop.
        if self.u.GetForegroundWindow() != hwnd or any(self.down(vk) for vk in (0x23, 0x7B, 0x1B)):
            self.release()
            return False
        _, x, y, bits = frame
        px, py = geometry.screen(x, y)
        if not self.dry_run and not self.u.SetCursorPos(px, py):
            raise OSError('Windows refused cursor movement')
        codes = tuple(self.keycode(k) for k in keys)
        if codes[0] == codes[1]:
            raise ValueError('Gameplay keys must be different')
        want = {vk for vk, mask in zip(codes, (5, 10)) if bits & mask}
        for vk in self.held - want:
            self._send_key(vk, True)
            self.held.remove(vk)
        for vk in want - self.held:
            # Record before sending, so error cleanup also attempts this key.
            self.held.add(vk)
            self._send_key(vk, False)
        return True
