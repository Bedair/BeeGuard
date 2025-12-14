import random
import shutil
from pathlib import Path

SRC = Path("processed_2class")
DST = Path("processed_2class_subset_2h")
CLASSES = ["normal", "stress"]

# 2s clips -> 3600 clips = 2 hours
CLIPS_PER_CLASS = 3600
SEED = 42

random.seed(SEED)
DST.mkdir(parents=True, exist_ok=True)

for c in CLASSES:
    src_dir = SRC / c
    dst_dir = DST / c
    dst_dir.mkdir(parents=True, exist_ok=True)

    files = list(src_dir.glob("*.wav"))
    random.shuffle(files)
    chosen = files[:CLIPS_PER_CLASS]

    if len(chosen) < CLIPS_PER_CLASS:
        print(f"[WARN] {c}: only {len(chosen)} clips available")

    for f in chosen:
        shutil.copy2(f, dst_dir / f.name)

    print(f"{c}: copied {len(chosen)} clips ({len(chosen)*2/3600:.2f} hours)")

print("\n✅ 2-hour subset ready at:", DST.resolve())
