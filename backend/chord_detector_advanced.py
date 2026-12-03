"""Controlled-vocabulary chord recognition.

This detector keeps the beat-synchronous HMM and bass/key analysis from the
project's strongest detector, but restricts every prediction to a deliberate,
musician-friendly chord vocabulary.  It never emits altered chords, augmented
chords, slash chords, or other speculative labels.
"""

from __future__ import annotations

import argparse

try:
    from .chord_detector_hmm import (
        ChordHMM,
        ChordState,
        DecodedBeat,
        BeatSynchronousFeatureExtractor,
        NOTES,
        _build_weighted_template,
        beats_to_segments,
        chords_to_dicts,
        estimate_key,
        post_process_segments,
        write_json,
    )
except ImportError:  # Supports ``python backend/chord_detector_advanced.py``.
    from chord_detector_hmm import (
        ChordHMM,
        ChordState,
        DecodedBeat,
        BeatSynchronousFeatureExtractor,
        NOTES,
        _build_weighted_template,
        beats_to_segments,
        chords_to_dicts,
        estimate_key,
        post_process_segments,
        write_json,
    )


# The only chord types this module is allowed to return.  Keep this list small:
# a wider vocabulary creates attractive-looking but unreliable false positives.
ALLOWED_QUALITIES: dict[str, tuple[tuple[int, ...], str]] = {
    "maj": ((0, 4, 7), ""),
    "min": ((0, 3, 7), "m"),
    "7": ((0, 4, 7, 10), "7"),
    "maj7": ((0, 4, 7, 11), "maj7"),
    "min7": ((0, 3, 7, 10), "m7"),
    "6": ((0, 4, 7, 9), "6"),
    "min6": ((0, 3, 7, 9), "m6"),
    "dim": ((0, 3, 6), "dim"),
    "dim7": ((0, 3, 6, 9), "dim7"),
    "min7b5": ((0, 3, 6, 10), "m7b5"),
    "add9": ((0, 2, 4, 7), "add9"),
    "9": ((0, 2, 4, 7, 10), "9"),
    "maj9": ((0, 2, 4, 7, 11), "maj9"),
    "min9": ((0, 2, 3, 7, 10), "m9"),
}


def build_allowed_states() -> list[ChordState]:
    """Create HMM states strictly from ``ALLOWED_QUALITIES``."""
    states: list[ChordState] = []
    for root, note in enumerate(NOTES):
        for quality, (intervals, suffix) in ALLOWED_QUALITIES.items():
            states.append(
                ChordState(
                    root=root,
                    quality=quality,
                    intervals=intervals,
                    template=_build_weighted_template(root, intervals),
                    label=note + suffix,
                )
            )
    return states


def simplify_chord(label: str) -> str:
    """Map rich labels to a readable triad/seventh-oriented display mode."""
    for suffix, replacement in (
        ("m7b5", "dim"), ("dim7", "dim"), ("maj9", "maj7"),
        ("min9", "m7"), ("add9", ""),
        ("min6", "m"), ("maj7", ""), ("m7", "m"), ("m6", "m"),
        ("9", "7"), ("7", ""), ("6", ""),
    ):
        if label.endswith(suffix):
            return label[:-len(suffix)] + replacement
    return label


def _simplify_segments(segments: list[dict]) -> list[dict]:
    """Simplify labels, then merge adjacent equal results without timeline gaps."""
    mapped = [dict(segment, chord=simplify_chord(str(segment["chord"]))) for segment in segments]
    merged: list[dict] = []
    for segment in mapped:
        if merged and merged[-1]["chord"] == segment["chord"]:
            previous = merged[-1]
            old_duration = previous["end"] - previous["start"]
            new_duration = segment["end"] - segment["start"]
            previous["end"] = segment["end"]
            previous["confidence"] = (
                previous["confidence"] * old_duration + segment["confidence"] * new_duration
            ) / max(old_duration + new_duration, 1e-10)
        else:
            merged.append(segment)
    return merged


def detect_chords_advanced(
    file_path: str,
    min_duration: float = 0.5,
    simple: bool = False,
    prefer_madmom: bool = True,
) -> tuple[list[dict], float]:
    """Recognize chords using the approved vocabulary only.

    ``simple`` changes display labels after decoding; it never changes the
    acoustic decision process, so the accurate and readable views agree on time.
    """
    print("Running controlled-vocabulary chord detector...")
    features = BeatSynchronousFeatureExtractor(
        prefer_madmom=prefer_madmom, chroma_kind="cqt"
    ).extract(file_path)
    states = build_allowed_states()
    key_root, key_mode, key_score = estimate_key(features.chroma.mean(axis=0))
    hmm = ChordHMM(states, key_root=key_root, key_mode=key_mode, emission_temperature=6.5)
    path, confidence = hmm.viterbi(features.chroma, features.bass_chroma)

    beats = [
        DecodedBeat(
            start=float(features.beat_times[index]),
            end=float(features.beat_times[index + 1]),
            state_index=int(state_index),
            chord=states[int(state_index)].label,
            confidence=float(confidence[index]),
        )
        for index, state_index in enumerate(path)
    ]
    segments = post_process_segments(
        beats_to_segments(beats), min_duration=min_duration, timeline_end=features.duration
    )
    if simple:
        segments = _simplify_segments(segments)
    print(f"   Estimated key: {NOTES[key_root]} {key_mode} (score {key_score:.2f})")
    return chords_to_dicts(segments), features.tempo


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled-vocabulary chord detector")
    parser.add_argument("file", help="Audio file to analyze")
    parser.add_argument("--json", dest="json_path", help="Write output to JSON")
    parser.add_argument("--min-duration", type=float, default=0.5)
    parser.add_argument("--simple", action="store_true", help="Show simplified chord names")
    parser.add_argument("--no-madmom", action="store_true", help="Use librosa beat tracking")
    args = parser.parse_args()
    chords, tempo = detect_chords_advanced(
        args.file, args.min_duration, simple=args.simple, prefer_madmom=not args.no_madmom
    )
    print(f"   Estimated tempo: {tempo:.1f} BPM")
    if args.json_path:
        write_json(chords, args.json_path)


if __name__ == "__main__":
    main()
