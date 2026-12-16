"""Small native control window; no browser, replay export, or server required."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess


def serve(ctx, url='http://127.0.0.1:24050', device='cpu', seed=None):
    import tkinter as tk
    from tkinter import ttk
    from .engine import Engine

    engine = Engine(ctx, url, device=device, dry_run=True, seed=seed)
    root = tk.Tk()
    root.title('osudude — Live play')
    root.geometry('650x505')
    frame = ttk.Frame(root, padding=18)
    frame.pack(fill='both', expand=True)
    status, model, title, detail = (tk.StringVar() for _ in range(4))
    ttk.Label(frame, text='osudude live play', font=('Segoe UI', 18)).pack(anchor='w')
    ttk.Label(frame, textvariable=status, font=('Segoe UI', 13)).pack(anchor='w', pady=8)
    ttk.Label(frame, textvariable=model).pack(anchor='w')
    ttk.Label(frame, textvariable=title, wraplength=600).pack(anchor='w', pady=8)
    ttk.Label(frame, text='Home: arm     End: disarm     F12 or Esc: emergency stop').pack(anchor='w')
    ttk.Label(frame, text='Use an offline, logged-out osu!stable session. Start at song select.').pack(anchor='w', pady=6)
    dry = tk.BooleanVar(value=True)
    hand = tk.BooleanVar(value=engine.hand)

    def change_mode():
        engine.disarm()
        # Only the input thread may release keys and switch the backend mode.
        engine.dry_run = dry.get()

    options = ttk.Frame(frame)
    options.pack(anchor='w', pady=6)
    ttk.Checkbutton(options, text='Dry run (preview only — no mouse or key input)',
                    variable=dry, command=change_mode).pack(side='left', padx=(0, 16))
    ttk.Checkbutton(options, text='Human hand', variable=hand,
                    command=lambda: engine.set_hand(hand.get())).pack(side='left')
    buttons = ttk.Frame(frame)
    buttons.pack(anchor='w', pady=8)

    def arm():
        if not engine.threads[-1].is_alive():
            engine.error = 'Input worker stopped. Close and reopen the companion.'
            return
        engine.error = ''
        engine.armed = True

    ttk.Button(buttons, text='Arm (Home)', command=arm).pack(side='left', padx=(0, 8))
    ttk.Button(buttons, text='Disarm (End)', command=lambda: engine.disarm('Off — stopped')).pack(side='left')
    calibration = ttk.LabelFrame(frame, text='Calibration (screen pixels; default stable layout)', padding=8)
    calibration.pack(fill='x', pady=6)
    values = [tk.StringVar(value=v) for v in ('0', '0', '1.0')]
    for label, value in zip(('X offset', 'Y offset', 'Scale'), values):
        ttk.Label(calibration, text=label).pack(side='left', padx=4)
        ttk.Entry(calibration, textvariable=value, width=7).pack(side='left')

    def calibrate():
        try:
            dx, dy, scale = map(lambda v: float(v.get()), values)
            import math
            if not all(math.isfinite(v) for v in (dx, dy, scale)) or not .5 <= scale <= 1.5:
                raise ValueError('Scale must be 0.5–1.5; offsets must be finite')
            engine.disarm()
            engine.calibration = dx, dy, scale
        except ValueError as e:
            engine.error = str(e)

    ttk.Button(calibration, text='Apply', command=calibrate).pack(side='left', padx=8)
    ttk.Label(frame, textvariable=detail, wraplength=600, foreground='#924600').pack(anchor='w', pady=8)

    telemetry_process = None

    def start_tosu():
        nonlocal telemetry_process
        if telemetry_process and telemetry_process.poll() is None:
            return
        # Existing installation only. Do not download or overwrite its configuration.
        candidates = [Path.home()/'Desktop/gosumemory_windows_386/tosu.exe',
                      ctx.cfg.stable_dir/'tosu.exe']
        exe = next((p for p in candidates if p.is_file()), None)
        if exe is None:
            engine.error = 'Install tosu and run it with POLL_RATE=10. See docs/live-play.md.'
            return
        env = dict(os.environ, POLL_RATE='10', PRECISE_DATA_POLL_RATE='10',
                   OPEN_DASHBOARD_ON_STARTUP='false', ENABLE_INGAME_OVERLAY='false',
                   ENABLE_AUTOUPDATE='false')
        telemetry_process = subprocess.Popen([str(exe)], cwd=exe.parent, env=env,
                                             creationflags=subprocess.CREATE_NO_WINDOW)

    ttk.Button(frame, text='Start installed tosu (10 ms updates)', command=start_tosu).pack(anchor='w')
    preview = tk.Canvas(frame, width=180, height=135, background='#20242b', highlightthickness=0)
    preview.pack(anchor='e')
    dot = preview.create_oval(0, 0, 7, 7, fill='#71d9c3', outline='')

    def refresh():
        status.set(engine.status)
        model.set(f'Model: {engine.model_name}   |   {engine.device}   |   Seed {engine.play_seed if engine.play_seed is not None else engine.seed}   |   '
                  f'{engine.inference_ms:.1f} ms / step')
        title.set(engine.title or 'Select a map in osu!')
        detail.set(engine.error or engine.champion_error or engine.telemetry.error)
        point = engine.point
        if point:
            x, y = point[1]*180/512, point[2]*135/384
            preview.coords(dot, x-3, y-3, x+3, y+3)
        root.after(50, refresh)

    def close():
        engine.close()
        if telemetry_process and telemetry_process.poll() is None:
            telemetry_process.terminate()
        root.destroy()

    root.protocol('WM_DELETE_WINDOW', close)
    engine.start()
    refresh()
    root.mainloop()
