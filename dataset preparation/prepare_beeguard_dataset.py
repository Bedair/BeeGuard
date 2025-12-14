import csv
import argparse
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

def normalize_spaces(s: str) -> str:
    return " ".join(s.split())

def safe_name(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in s)

def detect_state_from_name(name: str):
    n = normalize_spaces(name.lower())
    if "missing queen" in n or "no_queenbee" in n or "no queenbee" in n or "no queen" in n:
        return "stress"
    if "active" in n or "queenbee" in n:
        return "normal"
    return None

def parse_lab(lab_path: Path):
    lines = lab_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    segs = []
    for ln in lines[1:]:
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 3:
            continue
        try:
            start = float(parts[0]); end = float(parts[1]); tag = parts[2].lower()
        except ValueError:
            continue
        if end > start and tag == "bee":   # <- only keep bee
            segs.append((start, end))
    return segs

def load_audio(path: Path, sr: int):
    y, _ = librosa.load(path.as_posix(), sr=sr, mono=True)
    peak = np.max(np.abs(y)) + 1e-9
    return (y / peak).astype(np.float32)

def window_audio(y: np.ndarray, sr: int, win_s: float, hop_s: float):
    win = int(sr * win_s); hop = int(sr * hop_s)
    if len(y) < win:
        return []
    return [y[i:i+win] for i in range(0, len(y)-win+1, hop)]

def write_wav(out_path: Path, audio: np.ndarray, sr: int):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path.as_posix(), audio, sr, subtype="PCM_16")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=0.5)
    ap.add_argument("--max_hours_per_class", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    root = Path(args.root)
    raw_root = root / "raw"
    out_base = root / "processed_2class"
    meta_dir = root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    labels = ["normal", "stress"]
    for l in labels:
        (out_base / l).mkdir(parents=True, exist_ok=True)

    caps = {l: args.max_hours_per_class * 3600.0 for l in labels}
    written = {l: 0.0 for l in labels}

    # index audio by normalized stem
    audio_files = [p for p in raw_root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS]
    audio_index = {}
    for af in audio_files:
        key = normalize_spaces(af.stem)
        prev = audio_index.get(key)
        if prev is None or (prev.suffix.lower() != ".wav" and af.suffix.lower() == ".wav"):
            audio_index[key] = af

    lab_files = [p for p in raw_root.rglob("*.lab")]
    rng.shuffle(lab_files)

    def find_audio_for_lab(lab_path: Path):
        k = normalize_spaces(lab_path.stem)
        if k in audio_index:
            return audio_index[k]
        for kk, vv in audio_index.items():
            if kk.startswith(k) or k.startswith(kk):
                return vv
        return None

    rows = []
    skipped = []

    for lab in tqdm(lab_files, desc="TBON(2-class)"):
        audio_path = find_audio_for_lab(lab)
        if audio_path is None:
            skipped.append(f"No audio match for {lab.name}")
            continue

        state = detect_state_from_name(audio_path.name)
        if state not in labels:
            continue

        if written[state] >= caps[state]:
            continue

        try:
            y = load_audio(audio_path, args.sr)
        except Exception as e:
            skipped.append(f"Load fail {audio_path.name}: {e}")
            continue

        segs = parse_lab(lab)
        if not segs:
            continue

        base_id = safe_name(normalize_spaces(audio_path.stem))
        for si, (start_s, end_s) in enumerate(segs):
            if written[state] >= caps[state]:
                break
            start = int(start_s * args.sr); end = int(end_s * args.sr)
            if end - start < int(args.sr * args.win):
                continue
            frames = window_audio(y[start:end], args.sr, args.win, args.hop)
            for fi, fr in enumerate(frames):
                if written[state] >= caps[state]:
                    break
                out_name = f"tbon_{base_id}_seg{si:03d}_f{fi:05d}_{state}.wav"
                write_wav(out_base / state / out_name, fr, args.sr)
                written[state] += args.win
                rows.append([out_name, "TBON", state, state])

    # write metadata
    with open((meta_dir / "source_map_2class.csv").as_posix(), "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["filename","source","original_label","beeguard_label"])
        w.writerows(rows)
    (meta_dir / "skipped_files_2class.txt").write_text("\n".join(skipped), encoding="utf-8")

    print("\n✅ Done (2-class). Hours written:")
    for l in labels:
        print(f"  {l:6s}: {written[l]/3600.0:.2f} h")
    print(f"Output: {out_base}")

if __name__ == "__main__":
    main()
