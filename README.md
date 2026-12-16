# osudude

osudude plays osu!standard beatmaps locally with a trained model. Make an AI replay to watch, or use the Windows companion to preview how the model handles the map as you play.

**[Download osudude for Windows](https://github.com/domparrishhh/osudude/releases/latest)** · Choose **osudude-windows-x64.zip** under Assets.

## Get started

1. Extract the ZIP. Install [64-bit Python 3.14](https://www.python.org/downloads/windows/) with the launcher and Tcl/Tk enabled.
2. Double-click **Setup.cmd**. The first run downloads CPU PyTorch and the other dependencies.
3. Double-click **Make Replay.cmd**, pick an osu!standard `.osu` file, and wait for the path to appear. Open the generated `.osr` from `data\exports` in osu! with that beatmap installed.

## Live companion

Use a **logged-out, local osu!stable session**. Live automation is for offline demonstrations and must never be used to submit scores or play competitively.

1. Download the Windows build of [tosu](https://github.com/tosuapp/tosu/releases/latest) separately. Put the tosu executable in your osu!stable install folder and name it `tosu.exe`. If osu!stable is installed somewhere other than `%LOCALAPPDATA%\osu!`, see the configuration example below. You can also start tosu manually at `127.0.0.1:24050` with the poll rate set to 10 ms.
2. Open osu!stable at song select, then double-click **Live Companion.cmd**. Click **Start installed tosu (10 ms updates)** unless it is already running.
3. Leave **Dry run** checked for the first attempt. Select a map, press **Home** to arm, and start the map. The companion uses the local song clock and shows a preview without sending gameplay input.
4. For an offline input demonstration, manually turn off **Dry run**, return to song select, and arm again. **End** disarms. **F12** or **Esc** stops input. Close the companion when you are done.

If the companion cannot find a custom osu! folder, create `config.toml` beside the launchers:

```toml
[paths]
osu_stable_dir = 'D:\Games\osu!'
```

## Models and command-line options

- **r083** is the champion and the default in both launchers.
- **r102** is the latest completed round. It did not pass the promotion checks and is included for comparison.

From Command Prompt in the extracted folder:

```bat
"Make Replay.cmd" "C:\Maps\Example.osu" --mods DT --seed 42
"Make Replay.cmd" "C:\Maps\Example.osu" --model r102 --open
"Live Companion.cmd" --model r102
```

The model was trained on osu!standard replays, including plays by top players. This download contains playback code and the model weights. It excludes the trainer, optimizer checkpoints, collector, original replay data, and credentials. Live and exported playback use the same movement and timing layers. A generated replay is labeled as AI-generated.
