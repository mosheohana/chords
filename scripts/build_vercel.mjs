import { copyFileSync, mkdirSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const output = join(root, ".vercel-static");
const publicFiles = [
  "index.html",
  "algorithms.html",
  "app.js",
  "style.css",
  "he/index.html",
  "he/algorithms.html",
  "he/style.css",
  "media/fonts/chordlab-handwriting.woff2",
  "media/fonts/chordlab-handwriting.ttf",
  "outputs/media/herovideo2.mp4",
  "outputs/media/waiting video.mp4",
  "outputs/media/audio/song.mp3",
  "data/chords/song_chords_advanced.json",
  "data/lyrics/lyrics.json",
];

// Each build starts with a clean directory containing only public site assets.
rmSync(output, { recursive: true, force: true });
for (const file of publicFiles) {
  const destination = join(output, file);
  mkdirSync(dirname(destination), { recursive: true });
  copyFileSync(join(root, file), destination);
}
