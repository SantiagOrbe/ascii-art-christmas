# ASCII Christmas Story

A 16:9 Pygame animation designed for screen recording and short-form video.
Its procedural night scene follows the supplied `preview.jpeg` composition:
the girl stands left, the Christmas tree fills the center, and the boy stands
right, with snow and gifts along the lower edge. The reference image is not
used as a background; the scene is generated and rendered as colored ASCII.
The story plays once, then the boy and girl take turns jumping during a
30-second celebration finale. The star glows and twinkles above an expanded
pile of presents. Press **Space** to restart and **Esc** (or close the window)
to exit.

## Project layout

- `main.py` — 960×540 landscape window, command-line options, playback, and frame recording.
- `timeline.py` — phase boundaries and smooth progress values for the story.
- `procedural_scene.py` — NumPy-based supersampled scene, procedural foliage, lighting, characters, ornaments, snow, and gifts.
- `renderer.py` — luminance-to-ASCII mapping, color quantization, and story captions.
- `drawing.py` — monospace character-grid helper for text overlays.
- `requirements.txt` — Pygame window/recording and NumPy rendering dependencies.

## Run

Create a virtual environment and install the dependency into it:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The scene is generated procedurally with NumPy and rendered as shaded,
supersampled colored ASCII. Pygame is used for the dedicated landscape window
and optional PNG frame recording.

Set the story duration with `--duration` (seconds); the 30-second finale hold
is added afterward and can be changed with `--finale-hold`. Record frames at
30 FPS with `--record`; frames are written to `frames/` by default. Use
`--output PATH` to select a different recording folder. Use
`--finale-hold 0` to omit the celebration hold.

```powershell
.\.venv\Scripts\python.exe main.py --duration 20 --record
```

In VS Code, select `.venv\Scripts\python.exe` with **Python: Select Interpreter**
so Run/Debug uses the same environment where Pygame was installed. If you prefer
not to use a virtual environment, install with `python -m pip install -r
requirements.txt` and run the script with that same `python` command.
