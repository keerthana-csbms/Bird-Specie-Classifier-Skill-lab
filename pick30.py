# pick30.py
from pathlib import Path
import shutil

CHOSEN = [
    "Anna_Hummingbird", "Ruby_throated_Hummingbird",
    "Belted_Kingfisher", "Green_Kingfisher",
    "Scarlet_Tanager", "Yellow_bellied_Flycatcher",
    "Baltimore_Oriole", "Hooded_Oriole",
    "Painted_Bunting", "Indigo_Bunting",
    "Blue_Jay", "Florida_Jay",
    "Cardinal",
    "American_Goldfinch", "Yellow_headed_Blackbird",
    "Brown_Pelican", "White_Pelican",
    "Horned_Puffin", "Rhinoceros_Auklet",
    "Red_bellied_Woodpecker", "Red_headed_Woodpecker", "Pileated_Woodpecker",
    "Nighthawk", "Chuck_will_Widow",
    "Mallard", "Hooded_Merganser",
    # NEW clean replacements
    "American_Redstart", "Barn_Swallow", "Purple_Finch",
    "Boat_tailed_Grackle",   # keeping this one — f1 0.64 but visually unique
]

SRC = Path("dataset")
DST = Path("dataset30")
missing = []

for split in ("train", "val", "test"):
    for cls in CHOSEN:
        s, d = SRC/split/cls, DST/split/cls
        if not s.exists():
            missing.append((split, cls)); continue
        d.mkdir(parents=True, exist_ok=True)
        for f in s.iterdir():
            shutil.copy2(f, d/f.name)

if missing:
    print("⚠ MISSING:", missing)
else:
    print(f"✅ {len(CHOSEN)} classes copied to {DST.resolve()}")
    for split in ("train","val","test"):
        n = sum(1 for _ in (DST/split).glob("*/*.jpg"))
        print(f"  {split}: {n} images, {len(list((DST/split).iterdir()))} classes")
