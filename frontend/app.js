// ─── Backend URL ────────────────────────────────────────────────────────────
// Backend resolution:
// - `localhost` / `127.0.0.1` / `file:` -> use the local backend on port 8001
// - any other host -> use the deployed backend below
// You can override manually with `?backend=http://localhost:8001`
// or `localStorage.setItem("chordlab-backend-url", "http://localhost:8001")`.
const REMOTE_BACKEND_URL = "https://chords-lnp2.onrender.com";
const BACKEND_URL = resolveBackendUrl();
const DEMO_DATA_URL = window.location.protocol === "file:" ? BACKEND_URL : "";
const ANALYSIS_MAX_WAIT_MS = 10 * 60 * 1000;
const ANALYSIS_POLL_INTERVAL_MS = 2000;
const ANALYSIS_SESSION_STORAGE_KEY = "chordlab-analysis-session-id";
const ANALYSIS_REVISION_STORAGE_KEY = "chordlab-analysis-request-revision";
const DEFAULT_DETECTOR = "advanced";
const DEFAULT_BEATS_PER_CHORD = "4";
const PAGE_LANGUAGE = document.documentElement.lang.toLowerCase().startsWith("he") ? "he" : "en";
const UI_TEXT = {
  en: {
    heroPlay: "Play video",
    heroPause: "Pause video",
    soundOn: "Sound on",
    soundOff: "Sound off",
    play: "Play",
    pause: "Pause",
    loading: "Loading",
    uploadingAudio: "Uploading audio",
    processingAudio: "Processing audio",
    finishingAnalysis: "Finishing analysis",
    defaultDetectorLabel: "Advanced analysis",
    uploadComplete: "Upload complete",
    unexpectedStatus: "Received unexpected job status from server",
    analysisTimeout: "Analysis took too long. Please try again.",
    missingJobId: "The server did not return a job ID",
    analysisError: "Analysis error",
    analysisCancelled: "This analysis was replaced by a newer upload.",
    missingAnalysisChords: "The server returned a result without chords",
    noLocalFiles: "No local files loaded.",
    retainedResult: "The previous result remains visible.",
    legacyResult: "Legacy JSON",
    localRunner: "Local runner",
    previewLoaded: "A new audio preview is loaded. Chords still come from the selected JSON or the default result.",
    chordListMissing: "The chord list is empty or missing",
    resultShape: "Expected a result object with chords or a legacy chord array",
    lyricShape: "Expected an array of lyric rows with text and optional start/end values",
    defaultChordsError: "Could not load the default chord data",
    defaultLyricsError: "Could not load the default lyrics data",
    noMoreChords: "There are no more chords after this point.",
    upcomingChords: "Upcoming chords:",
    range: (start, end) => `${start} to ${end}`,
    lyricsStart: (time) => `Lyrics begin at ${time}`,
    lyricPosition: (estimated, current, total) => `${estimated ? "Estimated" : "Exact"} timing: line ${current} of ${total}`,
    chordSegments: (count) => `${count} chord segments`,
    currentFile: (name) => `Loaded now: ${name}`,
    uploadingFile: (name) => `Uploading: ${name}`,
    analyzedFile: (name, tempo) => `Analyzed: ${name}${tempo}`,
    createdSegments: (count, detector) => `Created ${count} chord segments (${detector})`,
    serverFailure: (message) => `The server could not analyze this file: ${message}`,
    rowObject: (row) => `Row ${row} is not a valid chord object`,
    rowTimes: (row) => `Row ${row} must contain finite start/end times`,
    rowNegative: (row) => `Row ${row} starts at a negative time`,
    rowDuration: (row) => `Row ${row} must end after it starts`,
    rowOverlap: (row) => `Row ${row} is out of order or overlaps the previous row`,
    rowChord: (row) => `Row ${row} must contain a chord name`,
    localAudio: (name) => `Audio: ${name} (playback only)`,
    localResult: (file, detector, count) => `Result: ${file} · ${detector} · ${count} chords`,
    localLoadError: (file, message) => `Could not load ${file}: ${message}.`,
    localChordCount: (count, detector) => `${count} chord segments · ${detector}`,
    lyricsLoaded: (count, file) => `Loaded ${count} lines from ${file}`,
    lyricsLoadError: (message) => `Could not load lyrics: ${message}`,
  },
  he: {
    heroPlay: "הפעלת הסרטון",
    heroPause: "השהיית הסרטון",
    soundOn: "הפעלת קול",
    soundOff: "השתקת קול",
    play: "ניגון",
    pause: "השהיה",
    loading: "טוען",
    uploadingAudio: "מעלה קובץ שמע",
    processingAudio: "מעבד את השמע",
    finishingAnalysis: "מסיים את הניתוח",
    defaultDetectorLabel: "ניתוח מתקדם",
    uploadComplete: "ההעלאה הושלמה",
    unexpectedStatus: "השרת החזיר מצב משימה לא צפוי",
    analysisTimeout: "הניתוח נמשך זמן רב מדי. אפשר לנסות שוב.",
    missingJobId: "השרת לא החזיר מזהה משימה",
    analysisError: "שגיאה בניתוח",
    analysisCancelled: "הניתוח הזה הוחלף בהעלאה חדשה יותר.",
    missingAnalysisChords: "השרת החזיר תוצאה בלי אקורדים",
    noLocalFiles: "לא נטענו קבצים מקומיים.",
    retainedResult: "התוצאה הקודמת נשארה מוצגת.",
    legacyResult: "JSON ישן",
    localRunner: "הרצה מקומית",
    previewLoaded: "קובץ שמע חדש נטען. האקורדים עדיין מגיעים מקובץ התוצאה שנבחר או מברירת המחדל.",
    chordListMissing: "רשימת האקורדים ריקה או חסרה",
    resultShape: "נדרש אובייקט תוצאה עם chords או מערך אקורדים ישן",
    lyricShape: "נדרש מערך שורות מילים עם text ואפשר גם start/end",
    defaultChordsError: "לא הצלחתי לטעון את נתוני האקורדים המוגדרים כברירת מחדל",
    defaultLyricsError: "לא הצלחתי לטעון את נתוני המילים המוגדרים כברירת מחדל",
    noMoreChords: "אין עוד אקורדים אחרי הנקודה הזו.",
    upcomingChords: "האקורדים הקרובים:",
    range: (start, end) => `${start} עד ${end}`,
    lyricsStart: (time) => `המילים יתחילו ב-${time}`,
    lyricPosition: (estimated, current, total) => `${estimated ? "תזמון משוער" : "תזמון מדויק"}: שורה ${current} מתוך ${total}`,
    chordSegments: (count) => `${count} מקטעי אקורדים`,
    currentFile: (name) => `נטען כרגע: ${name}`,
    uploadingFile: (name) => `מעלה קובץ: ${name}`,
    analyzedFile: (name, tempo) => `נותח: ${name}${tempo}`,
    createdSegments: (count, detector) => `נוצרו ${count} מקטעי אקורדים (${detector})`,
    serverFailure: (message) => `השרת לא ניתח את הקובץ: ${message}`,
    rowObject: (row) => `שורה ${row} אינה אובייקט אקורד תקין`,
    rowTimes: (row) => `שורה ${row} חייבת לכלול זמני start/end סופיים`,
    rowNegative: (row) => `שורה ${row} מתחילה בזמן שלילי`,
    rowDuration: (row) => `שורה ${row} חייבת להסתיים אחרי זמן ההתחלה`,
    rowOverlap: (row) => `שורה ${row} אינה מסודרת או חופפת לשורה הקודמת`,
    rowChord: (row) => `שורה ${row} חייבת לכלול שם אקורד`,
    localAudio: (name) => `שמע: ${name} (לניגון בלבד)`,
    localResult: (file, detector, count) => `תוצאה: ${file} · ${detector} · ${count} אקורדים`,
    localLoadError: (file, message) => `לא הצלחתי לטעון את ${file}: ${message}.`,
    localChordCount: (count, detector) => `${count} מקטעי אקורדים · ${detector}`,
    lyricsLoaded: (count, file) => `נטענו ${count} שורות מתוך ${file}`,
    lyricsLoadError: (message) => `לא הצלחתי לטעון מילים: ${message}`,
  },
};
const ui = UI_TEXT[PAGE_LANGUAGE];
// ────────────────────────────────────────────────────────────────────────────

const audio = document.querySelector("#audio");
const currentChord = document.querySelector("#currentChord");
const currentRange = document.querySelector("#currentRange");
const elapsed = document.querySelector("#elapsed");
const duration = document.querySelector("#duration");
const progressFill = document.querySelector("#progressFill");
const playPauseBtn = document.querySelector("#playPauseBtn");
const studioSeek = document.querySelector("#studioSeek");
const audioFile = document.querySelector("#audioFile");
const localAudioFile = document.querySelector("#localAudioFile");
const chordsFile = document.querySelector("#chordsFile");
const lyricsFile = document.querySelector("#lyricsFile");
const audioFileName = document.querySelector("#audioFileName");
const localResultsStatus = document.querySelector("#localResultsStatus");
const timeline = document.querySelector("#timeline");
const chordCount = document.querySelector("#chordCount");
const upNext = document.querySelector("#upNext");
const nextLabel = document.querySelector("#nextLabel");
const lyricsLine = document.querySelector("#lyricsLine");
const lyricsStatus = document.querySelector("#lyricsStatus");
const reanalyzeBtn = document.querySelector("#reanalyzeBtn");
const detectorPicker = document.querySelector("#detectorPicker");
const chordFormerOption = detectorPicker?.querySelector('[value="chordformer"]');
if (chordFormerOption && isLoopbackUrl(BACKEND_URL) && BACKEND_URL === window.location.origin) {
  chordFormerOption.hidden = false;
  chordFormerOption.disabled = false;
}
const analysisAnimation = document.querySelector("#analysisAnimation");
const analysisVideo = document.querySelector("#analysisVideo");
const analysisVideoMute = document.querySelector("#analysisVideoMute");
const analysisProgressFill = document.querySelector("#analysisProgressFill");
const analysisProgressLabel = document.querySelector("#analysisProgressLabel");
const heroVideo = document.querySelector("#heroVideo");
const heroVideoPlay = document.querySelector("#heroVideoPlay");
const heroVideoMute = document.querySelector("#heroVideoMute");
const heroVideoPlayIcon = document.querySelector(".hero-video-play-icon");
const heroVideoSoundIcon = document.querySelector(".hero-video-sound-icon");
const analysisVideoSoundIcon = document.querySelector(".analysis-video-sound-icon");
const workspaceSection = document.querySelector("#workspace");

let chords = [];
let lyrics = [];
let activeIndex = -1;
let activeLyricIndex = -1;
let selectedAudioUrl = null;
let lastUploadedFile = null;
let ambientFrame = null;
let ambientPointer = { x: window.innerWidth / 2, y: window.innerHeight * 0.24 };
let analysisProgressTimer = null;
let analysisInProgress = false;
let activeAnalysisRun = null;
let analysisSessionId = "";
let lastAnalysisRequestRevision = readStoredAnalysisRevision();
let localAudioName = "";
let localResultDetails = null;

function resolveBackendUrl() {
  const params = new URLSearchParams(window.location.search);
  const explicit = params.get("backend");
  const stored = window.localStorage?.getItem("chordlab-backend-url");
  const candidate = explicit ?? stored;

  if (candidate) {
    return normalizeBackendUrl(candidate);
  }

  const { protocol, hostname } = window.location;
  if (hostname === "localhost" || hostname === "127.0.0.1") {
    return window.location.origin;
  }
  if (protocol === "file:") {
    return "http://localhost:8001";
  }

  return normalizeBackendUrl(REMOTE_BACKEND_URL);
}

function normalizeBackendUrl(url) {
  return (url || "").trim().replace(/\/+$/, "");
}

function isLoopbackUrl(url) {
  return /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(url);
}

function generateAnalysisSessionId() {
  if (!window.crypto?.getRandomValues) return "";
  const bytes = new Uint8Array(16);
  window.crypto.getRandomValues(bytes);
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function getAnalysisSessionId() {
  const isValid = (value) => /^[0-9a-f]{32}$/.test(value || "");

  try {
    const stored = window.localStorage?.getItem(ANALYSIS_SESSION_STORAGE_KEY);
    if (isValid(stored)) {
      analysisSessionId = stored;
      return stored;
    }
  } catch (_) {
    // Storage can be unavailable in privacy modes; keep a page-stable fallback.
  }

  if (!isValid(analysisSessionId)) {
    analysisSessionId = generateAnalysisSessionId();
  }

  if (!isValid(analysisSessionId)) return "";

  try {
    window.localStorage?.setItem(ANALYSIS_SESSION_STORAGE_KEY, analysisSessionId);
    const confirmed = window.localStorage?.getItem(ANALYSIS_SESSION_STORAGE_KEY);
    if (isValid(confirmed)) {
      analysisSessionId = confirmed;
    }
  } catch (_) {
    // The valid in-memory ID still lets analysis proceed when storage is blocked.
  }

  return analysisSessionId;
}

function readStoredAnalysisRevision() {
  try {
    const stored = Number.parseInt(
      window.sessionStorage?.getItem(ANALYSIS_REVISION_STORAGE_KEY) || "0",
      10,
    );
    return Number.isSafeInteger(stored) && stored > 0 ? stored : 0;
  } catch (_) {
    return 0;
  }
}

function nextAnalysisRequestRevision() {
  const epochMicroseconds = typeof window.performance?.timeOrigin === "number"
    ? Math.floor((window.performance.timeOrigin + window.performance.now()) * 1000)
    : Date.now() * 1000;
  lastAnalysisRequestRevision = Math.max(epochMicroseconds, lastAnalysisRequestRevision + 1);

  try {
    window.sessionStorage?.setItem(
      ANALYSIS_REVISION_STORAGE_KEY,
      String(lastAnalysisRequestRevision),
    );
  } catch (_) {
    // Monotonicity remains page-local when session storage is unavailable.
  }

  return lastAnalysisRequestRevision;
}

function startAnalysisRun() {
  activeAnalysisRun?.controller.abort();
  const run = {
    controller: new AbortController(),
    requestRevision: nextAnalysisRequestRevision(),
  };
  activeAnalysisRun = run;
  return run;
}

function isCurrentAnalysisRun(run) {
  return activeAnalysisRun === run && !run.controller.signal.aborted;
}

function createAbortError() {
  if (typeof DOMException === "function") {
    return new DOMException("The analysis request was aborted", "AbortError");
  }
  const error = new Error("The analysis request was aborted");
  error.name = "AbortError";
  return error;
}

function isAbortError(error) {
  return error?.name === "AbortError";
}

function waitForNextPoll(signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(createAbortError());
      return;
    }

    const timeoutId = window.setTimeout(() => {
      signal.removeEventListener("abort", handleAbort);
      resolve();
    }, ANALYSIS_POLL_INTERVAL_MS);
    const handleAbort = () => {
      window.clearTimeout(timeoutId);
      reject(createAbortError());
    };
    signal.addEventListener("abort", handleAbort, { once: true });
  });
}

class AnalysisCancelledError extends Error {
  constructor() {
    super(ui.analysisCancelled);
    this.name = "AnalysisCancelledError";
  }
}

async function pollAnalysisJob(jobId, run) {
  const pollingStartedAt = Date.now();

  while (true) {
    await waitForNextPoll(run.controller.signal);
    if (!isCurrentAnalysisRun(run)) {
      throw createAbortError();
    }

    const pollRes = await fetch(`${BACKEND_URL}/api/job/${jobId}`, {
      signal: run.controller.signal,
    });
    const job = await pollRes.json();
    if (!isCurrentAnalysisRun(run)) {
      throw createAbortError();
    }

    if (job.status === "cancelled") {
      throw new AnalysisCancelledError();
    }
    if (!pollRes.ok) {
      throw new Error(job.error || `HTTP ${pollRes.status}`);
    }
    if (job.status === "done") {
      return job;
    }
    if (job.status === "error") {
      throw new Error(job.error || ui.analysisError);
    }
    if (job.status !== "pending" && job.status !== "processing") {
      throw new Error(ui.unexpectedStatus);
    }
    if (Date.now() - pollingStartedAt > ANALYSIS_MAX_WAIT_MS) {
      throw new Error(ui.analysisTimeout);
    }
  }
}

if ("scrollRestoration" in history) {
  history.scrollRestoration = "manual";
}

window.addEventListener("load", () => {
  if (window.location.hash) {
    history.replaceState(null, "", window.location.pathname + window.location.search);
  }
  window.scrollTo({ top: 0, left: 0, behavior: "auto" });
});

function updateAmbientLight() {
  ambientFrame = null;
  document.documentElement.style.setProperty("--cursor-x", `${ambientPointer.x}px`);
  document.documentElement.style.setProperty("--cursor-y", `${ambientPointer.y}px`);
}

window.addEventListener("pointermove", (event) => {
  if (event.pointerType !== "mouse") {
    return;
  }

  ambientPointer = { x: event.clientX, y: event.clientY };
  if (ambientFrame === null) {
    ambientFrame = requestAnimationFrame(updateAmbientLight);
  }
});

function updateHeroVideoControls() {
  if (heroVideoPlay && heroVideo) {
    heroVideoPlay.setAttribute("aria-label", heroVideo.paused ? ui.heroPlay : ui.heroPause);
    heroVideoPlayIcon?.classList.toggle("is-paused", heroVideo.paused);
  }
  if (heroVideoMute && heroVideo) {
    heroVideoMute.setAttribute("aria-label", heroVideo.muted ? ui.soundOn : ui.soundOff);
    heroVideoSoundIcon?.classList.toggle("is-muted", heroVideo.muted);
  }
}

heroVideoPlay?.addEventListener("click", () => {
  if (!heroVideo) {
    return;
  }

  if (heroVideo.paused) {
    heroVideo.play().catch(() => {
      updateHeroVideoControls();
    });
  } else {
    heroVideo.pause();
  }
  updateHeroVideoControls();
});

heroVideoMute?.addEventListener("click", () => {
  if (!heroVideo) {
    return;
  }

  heroVideo.muted = !heroVideo.muted;
  updateHeroVideoControls();
});

analysisVideoMute?.addEventListener("click", () => {
  if (!analysisVideo) {
    return;
  }

  analysisVideo.muted = !analysisVideo.muted;
  updateAnalysisVideoControls();
});

heroVideo?.addEventListener("play", updateHeroVideoControls);
heroVideo?.addEventListener("pause", updateHeroVideoControls);
updateHeroVideoControls();
analysisVideo?.addEventListener("volumechange", updateAnalysisVideoControls);
updateAnalysisVideoControls();

function muteHeroVideo() {
  if (!heroVideo || heroVideo.muted) {
    return;
  }

  heroVideo.muted = true;
  updateHeroVideoControls();
}

if (workspaceSection && "IntersectionObserver" in window) {
  const workspaceObserver = new IntersectionObserver((entries) => {
    const workspaceEntry = entries.find((entry) => entry.target === workspaceSection);
    if (workspaceEntry?.isIntersecting && workspaceEntry.intersectionRatio >= 0.35) {
      muteHeroVideo();
    }
  }, { threshold: [0.35] });

  workspaceObserver.observe(workspaceSection);
} else {
  window.addEventListener("scroll", () => {
    if (!workspaceSection) {
      return;
    }

    const rect = workspaceSection.getBoundingClientRect();
    if (rect.top < window.innerHeight * 0.65 && rect.bottom > window.innerHeight * 0.35) {
      muteHeroVideo();
    }
  }, { passive: true });
}

function formatTime(seconds) {
  if (!Number.isFinite(seconds)) {
    return "0:00";
  }

  const minutes = Math.floor(seconds / 60);
  const rest = Math.floor(seconds % 60).toString().padStart(2, "0");
  return `${minutes}:${rest}`;
}

function findChordIndex(time) {
  if (!chords.length) {
    return -1;
  }

  const exactIndex = chords.findIndex((item) => time >= item.start && time < item.end);
  if (exactIndex !== -1) {
    return exactIndex;
  }

  if (time < chords[0].start) {
    return 0;
  }

  return chords.length - 1;
}

function findChordAt(time) {
  const index = findChordIndex(time);
  return index >= 0 ? chords[index]?.chord : "";
}

function estimateLyricTimes() {
  if (!lyrics.length) {
    return;
  }

  const lastChordEnd = chords.length ? chords[chords.length - 1].end : audio.duration || 0;
  const songStart = chords[0]?.start || 0;
  const usableDuration = Math.max(lastChordEnd - songStart, lyrics.length);
  const lineDuration = usableDuration / lyrics.length;

  lyrics = lyrics.map((line, index) => {
    if (Number.isFinite(line.start) && Number.isFinite(line.end)) {
      return line;
    }

    const start = songStart + index * lineDuration;
    const end = index === lyrics.length - 1 ? lastChordEnd : start + lineDuration;
    return { ...line, start, end, estimated: true };
  });
}

function findLyricIndex(time) {
  if (!lyrics.length) {
    return -1;
  }

  const exactIndex = lyrics.findIndex((line) => time >= line.start && time < line.end);
  if (exactIndex !== -1) {
    return exactIndex;
  }

  if (time < lyrics[0].start) {
    return -1;
  }

  return lyrics.length - 1;
}

function renderLyricLine(index, currentTime) {
  const line = lyrics[index];
  if (!line) {
    lyricsLine.innerHTML = "";
    if (lyricsStatus && lyrics.length) {
      lyricsStatus.textContent = ui.lyricsStart(formatTime(lyrics[0].start));
    }
    return;
  }

  const words = line.text.split(/\s+/).filter(Boolean);
  const lineDuration = Math.max(line.end - line.start, words.length * 0.25);

  lyricsLine.replaceChildren();
  words.forEach((word, wordIndex) => {
    const wordStart = line.start + (lineDuration * wordIndex) / Math.max(words.length, 1);
    const wordElement = document.createElement("span");
    wordElement.className = "word";
    wordElement.dataset.chord = findChordAt(wordStart);
    wordElement.textContent = word;
    lyricsLine.appendChild(wordElement);
    if (wordIndex < words.length - 1) {
      lyricsLine.append(" ");
    }
  });

  const currentWord = Math.min(
    words.length - 1,
    Math.max(0, Math.floor(((currentTime - line.start) / lineDuration) * words.length)),
  );
  const wordElements = lyricsLine.querySelectorAll(".word");
  wordElements[currentWord]?.classList.add("active-word");

  if (lyricsStatus) {
    lyricsStatus.textContent = ui.lyricPosition(line.estimated, index + 1, lyrics.length);
  }

  activeLyricIndex = index;
}

function renderTimeline() {
  const total = chords.length ? chords[chords.length - 1].end : 1;
  timeline.innerHTML = "";

  chords.forEach((item, index) => {
    const segment = document.createElement("button");
    const width = Math.max(((item.end - item.start) / total) * 2600, 92);
    segment.className = "segment";
    segment.type = "button";
    segment.disabled = analysisInProgress;
    segment.style.setProperty("--segment-width", `${width}px`);
    segment.dataset.index = index;
    const chordLabel = document.createElement("strong");
    const timeLabel = document.createElement("span");
    chordLabel.textContent = item.chord;
    timeLabel.textContent = `${formatTime(item.start)}-${formatTime(item.end)}`;
    segment.append(chordLabel, timeLabel);
    segment.addEventListener("click", () => {
      audio.currentTime = item.start;
      audio.play();
    });
    timeline.appendChild(segment);
  });

  chordCount.textContent = ui.chordSegments(chords.length);
}

function centerTimelineSegment(segment) {
  const left = segment.offsetLeft - (timeline.clientWidth / 2) + (segment.clientWidth / 2);
  timeline.scrollTo({
    left,
    behavior: "smooth",
  });
}

function setChords(nextChords) {
  chords = nextChords;
  activeIndex = -1;
  renderTimeline();
  setActiveChord(findChordIndex(audio.currentTime));
  estimateLyricTimes();
  renderLyricLine(findLyricIndex(audio.currentTime), audio.currentTime);
}

function renderUpNext(index) {
  if (!upNext || !nextLabel) {
    return;
  }

  const nextChords = chords.slice(index + 1, index + 5);
  upNext.innerHTML = "";

  if (!nextChords.length) {
    nextLabel.textContent = ui.noMoreChords;
    return;
  }

  nextLabel.textContent = ui.upcomingChords;
  nextChords.forEach((item) => {
    const card = document.createElement("div");
    card.className = "next-card";
    const chordLabel = document.createElement("strong");
    const timeLabel = document.createElement("span");
    chordLabel.textContent = item.chord;
    timeLabel.textContent = `${formatTime(item.start)}-${formatTime(item.end)}`;
    card.append(chordLabel, timeLabel);
    upNext.appendChild(card);
  });
}

function updateLyricsChord(chord) {
  const activeWord = lyricsLine.querySelector(".active-word");
  if (activeWord) {
    activeWord.dataset.chord = chord;
  }
}

function setActiveChord(index) {
  if (index === activeIndex || index < 0) {
    return;
  }

  const previous = timeline.querySelector(".segment.active");
  if (previous) {
    previous.classList.remove("active");
  }

  const segment = timeline.querySelector(`[data-index="${index}"]`);
  if (segment) {
    segment.classList.add("active");
    centerTimelineSegment(segment);
  }

  const item = chords[index];
  currentChord.textContent = item.chord;
  currentRange.textContent = ui.range(formatTime(item.start), formatTime(item.end));
  updateLyricsChord(item.chord);
  renderUpNext(index);
  activeIndex = index;
}

function setAnalysisUi(isAnalyzing) {
  if (isAnalyzing) {
    audio.pause();
  }
  if (playPauseBtn) {
    playPauseBtn.disabled = isAnalyzing;
  }
  for (const segment of timeline.querySelectorAll("button.segment")) {
    segment.disabled = isAnalyzing;
  }
  analysisAnimation?.toggleAttribute("hidden", !isAnalyzing);
  audio.closest(".main-chord-display")?.classList.toggle("is-analyzing", isAnalyzing);
  if (analysisVideo) {
    if (isAnalyzing) {
      setAnalysisProgress(8, ui.uploadingAudio);
      analysisVideo.currentTime = 0;
      analysisVideo.play().catch(() => {});
      startAnalysisProgressLoop();
    } else {
      stopAnalysisProgressLoop();
      analysisVideo.pause();
      analysisVideo.currentTime = 0;
      setAnalysisProgress(0, ui.loading);
    }
    updateAnalysisVideoControls();
  }
}

function updateAnalysisVideoControls() {
  if (analysisVideoMute && analysisVideo) {
    analysisVideoMute.setAttribute("aria-label", analysisVideo.muted ? ui.soundOn : ui.soundOff);
    analysisVideoSoundIcon?.classList.toggle("is-muted", analysisVideo.muted);
  }
}

function setAnalysisProgress(progress, label) {
  if (analysisProgressFill) {
    analysisProgressFill.style.width = `${Math.max(0, Math.min(progress, 100))}%`;
  }
  if (analysisProgressLabel && label) {
    analysisProgressLabel.textContent = label;
  }
}

function startAnalysisProgressLoop() {
  if (analysisProgressTimer !== null) {
    clearInterval(analysisProgressTimer);
  }

  analysisProgressTimer = window.setInterval(() => {
    if (!analysisProgressFill) {
      return;
    }

    const currentWidth = Number.parseFloat(analysisProgressFill.style.width || "0");
    if (currentWidth < 88) {
      setAnalysisProgress(Math.min(currentWidth + 4, 88), ui.processingAudio);
    }
  }, 1600);
}

function stopAnalysisProgressLoop() {
  if (analysisProgressTimer !== null) {
    clearInterval(analysisProgressTimer);
    analysisProgressTimer = null;
  }
}

function updatePlaybackUi() {
  const currentTime = audio.currentTime;
  const audioDuration = audio.duration || (chords.length ? chords[chords.length - 1].end : 0);
  const index = findChordIndex(currentTime);
  const lyricIndex = findLyricIndex(currentTime);

  elapsed.textContent = formatTime(currentTime);
  duration.textContent = formatTime(audioDuration);
  progressFill.style.width = audioDuration ? `${(currentTime / audioDuration) * 100}%` : "0%";
  if (studioSeek) {
    studioSeek.value = audioDuration ? String(Math.round((currentTime / audioDuration) * 1000)) : "0";
  }
  if (playPauseBtn) {
    const isPlaying = !audio.paused && !audio.ended;
    playPauseBtn.classList.toggle("is-playing", isPlaying);
    playPauseBtn.setAttribute("aria-label", isPlaying ? ui.pause : ui.play);
  }
  setActiveChord(index);
  renderLyricLine(lyricIndex, currentTime);
}

function loadSelectedAudioPreview(file, options = {}) {
  if (!file) {
    return;
  }

  const {
    updateUploadStatus = true,
    announcePreview = true,
  } = options;

  if (selectedAudioUrl) {
    URL.revokeObjectURL(selectedAudioUrl);
  }

  selectedAudioUrl = URL.createObjectURL(file);
  audio.pause();
  audio.src = selectedAudioUrl;
  audio.load();
  activeIndex = -1;
  activeLyricIndex = -1;

  elapsed.textContent = "0:00";
  duration.textContent = "0:00";
  progressFill.style.width = "0%";
  if (announcePreview) {
    currentRange.textContent = ui.previewLoaded;
  }

  if (updateUploadStatus && audioFileName) {
    audioFileName.textContent = ui.currentFile(file.name);
  }

  updatePlaybackUi();
}

async function analyzeSelectedAudio(file) {
  if (!file) {
    return;
  }

  const run = startAnalysisRun();
  const detector = chordFormerOption?.disabled === false && detectorPicker.value === "chordformer"
    ? "chordformer"
    : DEFAULT_DETECTOR;
  const detectorLabel = detector === "chordformer" ? "ChordFormer" : ui.defaultDetectorLabel;
  const formData = new FormData();
  formData.append("audio", file);
  formData.append("beatsPerChord", DEFAULT_BEATS_PER_CHORD);
  formData.append("detector", detector);
  const sessionId = getAnalysisSessionId();
  if (sessionId) {
    formData.append("analysisSessionId", sessionId);
    formData.append("analysisRequestRevision", String(run.requestRevision));
  }

  if (audioFileName) {
    audioFileName.textContent = ui.uploadingFile(file.name);
  }
  currentRange.textContent = "";
  analysisInProgress = true;
  for (const control of [detectorPicker, reanalyzeBtn]) {
    if (control) control.disabled = true;
  }
  setAnalysisUi(true);

  try {
    // 1. Upload file → get job ID immediately
    const uploadRes = await fetch(`${BACKEND_URL}/api/analyze-audio`, {
      method: "POST",
      body: formData,
      signal: run.controller.signal,
    });
    const uploadData = await uploadRes.json();
    if (!isCurrentAnalysisRun(run)) throw createAbortError();
    if (uploadData.status === "cancelled") throw new AnalysisCancelledError();
    if (!uploadRes.ok) throw new Error(uploadData.error || `HTTP ${uploadRes.status}`);

    if (Array.isArray(uploadData.chords)) {
      setAnalysisProgress(100, ui.finishingAnalysis);
      applyAnalysisResult(uploadData, file, detectorLabel);
      return;
    }

    const jobId = uploadData.jobId;
    if (!jobId) {
      throw new Error(ui.missingJobId);
    }
    if (audioFileName) {
      audioFileName.textContent = file.name;
    }
    setAnalysisProgress(34, ui.uploadComplete);
    startAnalysisProgressLoop();

    // 2. Poll until done
    const result = await pollAnalysisJob(jobId, run);

    // 3. Load results
    if (!isCurrentAnalysisRun(run)) throw createAbortError();
    setAnalysisProgress(100, ui.finishingAnalysis);
    applyAnalysisResult(result, file, detectorLabel);

  } catch (error) {
    if (!isCurrentAnalysisRun(run) || isAbortError(error)) {
      return;
    }

    loadSelectedAudioPreview(file);
    if (audioFileName) {
      audioFileName.textContent = `${file.name}`;
    }
    currentRange.textContent = error instanceof AnalysisCancelledError
      ? ui.analysisCancelled
      : ui.serverFailure(error.message);
  } finally {
    if (activeAnalysisRun === run) {
      activeAnalysisRun = null;
      analysisInProgress = false;
      for (const control of [detectorPicker, reanalyzeBtn]) {
        if (control) control.disabled = false;
      }
      setAnalysisUi(false);
    }
  }
}

function applyAnalysisResult(result, file, detectorLabel) {
  if (!Array.isArray(result.chords)) {
    throw new Error(ui.missingAnalysisChords);
  }

  if (selectedAudioUrl) {
    URL.revokeObjectURL(selectedAudioUrl);
    selectedAudioUrl = null;
  }

  audio.pause();
  audio.src = absoluteBackendUrl(result.audioUrl);
  audio.load();
  setChords(result.chords);
  elapsed.textContent = "0:00";
  duration.textContent = "0:00";
  progressFill.style.width = "0%";

  const tempoText = result.tempo ? ` · ${Math.round(result.tempo)} BPM` : "";
  if (audioFileName) {
    audioFileName.textContent = ui.analyzedFile(file.name, tempoText);
  }
  currentRange.textContent = ui.createdSegments(result.chords.length, detectorLabel);
}

function absoluteBackendUrl(path) {
  if (!path) {
    return "";
  }

  if (/^https?:\/\//i.test(path) || path.startsWith("blob:")) {
    return path;
  }

  return `${BACKEND_URL}${path.startsWith("/") ? "" : "/"}${path}`;
}

function validateChordRows(rows) {
  if (!Array.isArray(rows) || rows.length === 0) {
    throw new Error(ui.chordListMissing);
  }

  let previousEnd = -Infinity;
  return rows.map((row, index) => {
    const rowNumber = index + 1;
    if (!row || typeof row !== "object" || Array.isArray(row)) {
      throw new Error(ui.rowObject(rowNumber));
    }

    const { start, end } = row;
    const chord = typeof row.chord === "string" ? row.chord.trim() : "";
    if (!Number.isFinite(start) || !Number.isFinite(end)) {
      throw new Error(ui.rowTimes(rowNumber));
    }
    if (start < 0) {
      throw new Error(ui.rowNegative(rowNumber));
    }
    if (end <= start) {
      throw new Error(ui.rowDuration(rowNumber));
    }
    if (start < previousEnd) {
      throw new Error(ui.rowOverlap(rowNumber));
    }
    if (!chord) {
      throw new Error(ui.rowChord(rowNumber));
    }

    previousEnd = end;
    return { ...row, start, end, chord };
  });
}

function parseChordResult(parsed) {
  if (Array.isArray(parsed)) {
    return {
      rows: validateChordRows(parsed),
      detector: ui.legacyResult,
    };
  }

  if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.chords)) {
    throw new Error(ui.resultShape);
  }

  const detector = typeof parsed.detector === "string" && parsed.detector.trim()
    ? parsed.detector.trim()
    : ui.localRunner;
  return {
    rows: validateChordRows(parsed.chords),
    detector,
  };
}

function renderLocalResultsStatus(errorMessage = "") {
  if (!localResultsStatus) {
    return;
  }

  if (errorMessage) {
    localResultsStatus.dataset.state = "error";
    localResultsStatus.textContent = `${errorMessage} ${ui.retainedResult}`;
    return;
  }

  delete localResultsStatus.dataset.state;
  const details = [];
  if (localAudioName) {
    details.push(ui.localAudio(localAudioName));
  }
  if (localResultDetails) {
    details.push(ui.localResult(
      localResultDetails.fileName,
      localResultDetails.detector,
      localResultDetails.count,
    ));
  }
  localResultsStatus.textContent = details.length ? details.join(" | ") : ui.noLocalFiles;
}

async function loadSelectedChordsFile(file) {
  if (!file) {
    return;
  }

  try {
    const text = await file.text();
    const parsed = JSON.parse(text);
    const result = parseChordResult(parsed);

    setChords(result.rows);
    localResultDetails = {
      count: result.rows.length,
      detector: result.detector,
      fileName: file.name,
    };
    chordCount.textContent = ui.localChordCount(result.rows.length, result.detector);
    renderLocalResultsStatus();
  } catch (error) {
    renderLocalResultsStatus(ui.localLoadError(file.name, error.message));
  }
}

function validateLyricRows(rows) {
  return Array.isArray(rows) && rows.every((row) => (
    typeof row.text === "string"
    && (
      row.start === undefined
      || row.start === null
      || Number.isFinite(row.start)
    )
    && (
      row.end === undefined
      || row.end === null
      || Number.isFinite(row.end)
    )
  ));
}

async function loadSelectedLyricsFile(file) {
  if (!file) {
    return;
  }

  try {
    const text = await file.text();
    const parsed = JSON.parse(text);

    if (!validateLyricRows(parsed)) {
      throw new Error(ui.lyricShape);
    }

    lyrics = parsed;
    activeLyricIndex = -1;
    estimateLyricTimes();
    renderLyricLine(findLyricIndex(audio.currentTime), audio.currentTime);

    if (lyricsStatus) {
      lyricsStatus.textContent = ui.lyricsLoaded(lyrics.length, file.name);
    }
  } catch (error) {
    if (lyricsStatus) {
      lyricsStatus.textContent = ui.lyricsLoadError(error.message);
    }
  }
}

async function loadChords() {
  try {
    const response = await fetch(
      `${DEMO_DATA_URL}/data/chords/song_chords_advanced.json?v=${Date.now()}`,
      { cache: "no-store" },
    );
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    chords = await response.json();
    renderTimeline();
    setActiveChord(0);
  } catch (error) {
    currentChord.textContent = "!";
    currentRange.textContent = ui.defaultChordsError;
    chordCount.textContent = error.message;
  }
}

async function loadLyrics() {
  try {
    const response = await fetch(
      `${DEMO_DATA_URL}/data/lyrics/lyrics.json?v=${Date.now()}`,
      { cache: "no-store" },
    );
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    lyrics = await response.json();
    estimateLyricTimes();
    renderLyricLine(0, 0);
  } catch (error) {
    if (lyricsStatus) {
      lyricsStatus.textContent = `${ui.defaultLyricsError}: ${error.message}`;
    }
  }
}

audio.addEventListener("loadedmetadata", updatePlaybackUi);
audio.addEventListener("timeupdate", updatePlaybackUi);
audio.addEventListener("play", updatePlaybackUi);
audio.addEventListener("pause", updatePlaybackUi);
audio.addEventListener("ended", updatePlaybackUi);
audio.addEventListener("seeked", updatePlaybackUi);
playPauseBtn?.addEventListener("click", () => {
  if (audio.paused || audio.ended) {
    audio.play().catch(() => {
      updatePlaybackUi();
    });
  } else {
    audio.pause();
  }
});
studioSeek?.addEventListener("input", () => {
  const audioDuration = audio.duration || (chords.length ? chords[chords.length - 1].end : 0);
  if (!audioDuration) {
    return;
  }

  audio.currentTime = (Number(studioSeek.value) / 1000) * audioDuration;
  updatePlaybackUi();
});
audioFile?.addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (file) {
    lastUploadedFile = file;
    if (reanalyzeBtn) reanalyzeBtn.hidden = false;
  }
  event.target.value = "";
  analyzeSelectedAudio(file);
});

localAudioFile?.addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (!file) {
    return;
  }

  loadSelectedAudioPreview(file, {
    updateUploadStatus: false,
    announcePreview: false,
  });
  localAudioName = file.name;
  renderLocalResultsStatus();
  event.target.value = "";
});

chordsFile?.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  await loadSelectedChordsFile(file);
  event.target.value = "";
});

reanalyzeBtn?.addEventListener("click", () => {
  if (lastUploadedFile) analyzeSelectedAudio(lastUploadedFile);
});
lyricsFile?.addEventListener("change", (event) => {
  loadSelectedLyricsFile(event.target.files?.[0]);
});

async function init() {
  await loadChords();
  await loadLyrics();
  estimateLyricTimes();
  updatePlaybackUi();
}

init();
