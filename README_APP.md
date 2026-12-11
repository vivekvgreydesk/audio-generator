# Sonic Forge

React + FastAPI UI for a local text-to-audio model.

## Run locally

### 1. Install the lightweight dependencies

```bash
/home/gdiplserver2/miniforge3/bin/python3 -m pip install --no-cache-dir -r requirements.txt
```

Place the downloaded `stable-audio-3-small-sfx/` checkpoint in the project root. Install the shared official runtime without dependency resolution so your existing PyTorch build is not replaced:

```bash
/home/gdiplserver2/miniforge3/bin/python3 -m pip install --no-cache-dir --no-deps torchaudio==2.11.1
/home/gdiplserver2/miniforge3/bin/python3 -m pip install --no-cache-dir --no-deps git+https://github.com/Stability-AI/stable-audio-3.git
```

The SFX model generates 44.1 kHz stereo audio and is intended for short sound-effect prompts such as animals, vehicles, nature, and household sounds.

### 2. Start the app

From the project root, one command starts both the FastAPI model server and the React app:

```bash
npm run dev
```

If this is the first frontend install, run `npm run frontend:install` once before `npm run dev`.

The browser opens automatically at http://localhost:1212. The React app always binds to port `1212` in development and preview mode. Generate an audio clip, play it in the result card, or download the WAV file.

The internal FastAPI model API uses port `2121`; you do not need to open it in the browser.

The UI is implemented in `frontend/src/App.jsx` and `frontend/src/main.jsx`. Vite requires the small `frontend/index.html` file as the browser entry point; it only mounts the React app and contains no UI logic.

The UI caps its slider at 120 seconds, matching the configured Stable Audio duration limit.
