"""Standalone live and replay launcher."""
import argparse
import json
import os
from pathlib import Path

from .app import make_ctx
from .config import PROJECT_ROOT


def select_model(ctx, models, requested):
    ctx.playback_model = requested
    for version, model in models.items():
        path = PROJECT_ROOT / "models" / version
        if not (path / "model.pt").is_file():
            raise ValueError(f"Model file missing: {version}/model.pt. Extract the full release ZIP.")
        info = {key: model[key] for key in ("temperature", "key_change_weight", "focus")}
        ctx.db.ex(
            "INSERT INTO models(version, created_at, updated_at, arch, hparams, data_json, status, path) "
            "VALUES (?, 0, 0, ?, ?, ?, ?, ?) ON CONFLICT(version) DO UPDATE SET "
            "status=excluded.status, path=excluded.path, arch=excluded.arch, "
            "hparams=excluded.hparams, data_json=excluded.data_json",
            (version, model["arch"], json.dumps(model["hparams"]), json.dumps(info),
             model["status"], str(path)),
        )


def pick_map():
    from tkinter import Tk, filedialog

    dialog = Tk()
    dialog.withdraw()
    try:
        return filedialog.askopenfilename(title="Choose an osu!standard beatmap",
                                          filetypes=[("osu! beatmap", "*.osu")])
    finally:
        dialog.destroy()


def main():
    manifest = PROJECT_ROOT / "models" / "models.json"
    if not manifest.is_file():
        raise SystemExit("Model files are missing. Download and extract the Windows ZIP from GitHub Releases.")
    models = json.loads(manifest.read_text(encoding="utf-8"))
    default_model = next(name for name, model in models.items() if model["status"] == "champion")
    parser = argparse.ArgumentParser(prog="osudude")
    parser.add_argument("--config", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("live", help="open the Windows companion")
    live.add_argument("--telemetry", default="http://127.0.0.1:24050")
    replay = commands.add_parser("export", help="generate an offline replay")
    replay.add_argument("beatmap", nargs="?", help="a .osu file or a song search")
    replay.add_argument("--mods", default="NM")
    replay.add_argument("--out", type=Path)
    replay.add_argument("--open", action="store_true", help="open the replay in osu!")
    for command in (live, replay):
        command.add_argument("--model", choices=models, default=default_model)
        command.add_argument("--seed", type=int)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    ctx = make_ctx(args.config)
    try:
        select_model(ctx, models, args.model)
        if args.command == "live":
            from .live.companion import serve

            serve(ctx, args.telemetry, args.device, args.seed)
            return
        beatmap = args.beatmap or pick_map()
        if not beatmap:
            return
        import torch

        from .ml.export import export_plays, resolve

        if args.device == "cpu":
            torch.set_num_threads(1)
        paths = export_plays(ctx, resolve(ctx, beatmap), args.mods, out_dir=args.out,
                             seed=args.seed, device=args.device, version=args.model)
        for path in paths:
            print(f"Replay saved to {path}")
        if args.open and paths:
            os.startfile(paths[0])
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"osudude: {error}\n")


if __name__ == "__main__":
    main()
