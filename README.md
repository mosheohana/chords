# ChordLab

ChordLab is a small web app for playing a song and viewing its chords on a timeline.

The app can load:
- an audio file
- a chord JSON file
- a lyrics JSON file


Live site:

[English](https://chords-chi.vercel.app/) · [Hebrew](https://chords-chi.vercel.app/he/)

## Project Structure

```text
frontend/               Public English and Hebrew site
  index.html            English studio
  he/                   Hebrew pages and language-specific styling
  style.css             Shared styling
  app.js                Player, chord timeline, lyrics display
  media/                Site video, demo audio, and handwriting font
  data/                 Demo chords and lyrics
backend/                Python analysis API and detectors
  requirements.txt      Python dependencies
  scripts/              Neural-detector runners
  tests/                API and neural-runner tests
evals/audio/fixtures/   Audio for local evaluation
scripts/                Development tools
server.py               Local launcher
render.yaml             Render service configuration
```


## Main Tools Used

- HTML, CSS, and vanilla JavaScript for the frontend.
- Python for audio analysis scripts.
- librosa for chroma features, beat tracking, and audio utilities.
- madmom for chord recognition and beat tracking experiments.
- Basic Pitch for note-based chord detection experiments.
- NumPy for signal and vector calculations.
- Vercel for hosting the frontend.

## Run Locally

The easiest way to work locally right now is to run the built-in Python server.
It serves both the frontend and the analysis API, so the browser can upload audio,
analyze it on your machine, and show chord changes in real time during playback.

```powershell
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.venv\Scripts\python.exe server.py
```

Then open:

[http://localhost:8001](http://localhost:8001)

`app.js` now switches to the local backend automatically when the site is opened
from `localhost`, `127.0.0.1`, or `file:`. If needed, you can override the backend
with `?backend=http://localhost:8001`.

## Deployment

Set the Vercel project's Root Directory to `frontend` and its production branch
to `main`. Vercel serves the site directly from that directory. The upload and
analysis API runs in `backend` on Render. The demo audio, chords, and lyrics are
served by Vercel, and analysis requests go directly from the browser to Render.
ChordFormer is a local option. See [the local detector guide](docs/local-neural-detectors.md).

To restore a prior release, roll back Vercel to the previous production
deployment and, if the API changed, restore the previous deployment in Render.
Revert the release commit in Git to keep the next deployment aligned.

## Detector Scripts

### `chord_detector_madmom.py`

Madmom-only chord detection. This is the cleanest current detector.

```powershell
.venv\Scripts\python.exe backend/chord_detector_madmom.py "evals/audio/fixtures/song2.mp3" --json "data/chords/song2_chords_madmom_only.json" --min-duration 0.5
```

### `chord_detector_pro.py`

Hybrid detector. Tries madmom first, then falls back to Basic Pitch.

```powershell
.venv\Scripts\python.exe backend/chord_detector_pro.py "evals/audio/fixtures/song2.mp3" --json "data/chords/song2_chords_pro.json" --engine auto --beats 4 --min-duration 0.5
```

### `chord_detector_hmm.py`

Beat-synchronous HMM detector. Uses HPSS, beat-level CQT chroma, bass chroma,
key-aware non-uniform transitions, Viterbi decoding, confidence scores, and
short-segment smoothing.

```powershell
.venv\Scripts\python.exe backend/chord_detector_hmm.py "evals/audio/fixtures/song2.mp3" --json "data/chords/song2_chords_hmm.json" --compare-naive --min-duration 0.5
```

### `chord_detector_basic.py`

Fast librosa/chroma-based detector.

### `chord_detector_bp.py`

Basic Pitch-based detector.

## Lyrics Alignment

`scripts/align_lyrics_auto.py` creates estimated line timestamps from an audio file and an existing lyrics JSON file.

```powershell
.venv\Scripts\python.exe scripts/align_lyrics_auto.py "frontend/media/audio/song.mp3" "frontend/data/lyrics/lyrics.json" --json "data/lyrics/lyrics_aligned_auto.json" --first-line-start 16
```

This is only an estimated alignment. A future version should use proper forced alignment.

## Future Work

- Add a real backend for automatic chord detection from uploaded audio.
- Add detector selection in the UI.
- Add job status for long audio processing.
- Add automatic lyrics alignment with Whisper or WhisperX.
- Add optional YouTube URL support through a backend.
- Add manual editing for chords and lyric timing.
