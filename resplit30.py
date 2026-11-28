# resplit30.py
import shutil, random
from pathlib import Path

random.seed(42)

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
# Pull from raw CUB images (all available images, not just original train)
CUB = Path("CUB_200_2011")
OUT = Path("dataset30")
if OUT.exists(): shutil.rmtree(OUT)

img_to_cls = {}
for line in (CUB/"image_class_labels.txt").read_text().strip().splitlines():
    iid, cid = line.split(); img_to_cls[int(iid)] = int(cid)

id_to_name = {}
for line in (CUB/"classes.txt").read_text().strip().splitlines():
    cid, name = line.split(" ", 1); id_to_name[int(cid)] = name.split(".", 1)[1]

img_path = {}
for line in (CUB/"images.txt").read_text().strip().splitlines():
    iid, rel = line.split(" ", 1); img_path[int(iid)] = CUB/"images"/rel

per_class = {}
for iid, cid in img_to_cls.items():
    name = id_to_name[cid]
    if name in CHOSEN:
        per_class.setdefault(name, []).append(img_path[iid])

for name, paths in per_class.items():
    random.shuffle(paths)
    n = len(paths)
    n_tr = int(n * 0.6); n_va = int(n * 0.2)
    splits = {
        "train": paths[:n_tr],
        "val":   paths[n_tr:n_tr+n_va],
        "test":  paths[n_tr+n_va:],
    }
    for split, files in splits.items():
        d = OUT/split/name; d.mkdir(parents=True, exist_ok=True)
        for f in files: shutil.copy2(f, d/f.name)
    print(f"{name:30s} n={n:3d}  train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")

print("\nDone. dataset30/ rebuilt with 60/20/20 split.")
