import shutil, random
from pathlib import Path
from collections import defaultdict

random.seed(42)
CUB = Path("CUB_200_2011")
OUT = Path("dataset")

id_to_name = {}
for line in (CUB/"classes.txt").read_text().strip().splitlines():
    cid, name = line.split(" ", 1)
    id_to_name[int(cid)] = name.split(".", 1)[1]

img_to_cls = {}
for line in (CUB/"image_class_labels.txt").read_text().strip().splitlines():
    iid, cid = line.split(); img_to_cls[int(iid)] = int(cid)

img_is_train = {}
for line in (CUB/"train_test_split.txt").read_text().strip().splitlines():
    iid, tr = line.split(); img_is_train[int(iid)] = bool(int(tr))

img_path = {}
for line in (CUB/"images.txt").read_text().strip().splitlines():
    iid, rel = line.split(" ", 1); img_path[int(iid)] = CUB/"images"/rel

by_class = defaultdict(lambda: {"train": [], "test": []})
for iid, cid in img_to_cls.items():
    by_class[cid]["train" if img_is_train[iid] else "test"].append(iid)

for cid, g in by_class.items():
    random.shuffle(g["train"])
    n = max(1, int(len(g["train"]) * 0.1))
    g["val"], g["train"] = g["train"][:n], g["train"][n:]

for cid, g in by_class.items():
    for split in ("train","val","test"):
        dest = OUT/split/id_to_name[cid]
        dest.mkdir(parents=True, exist_ok=True)
        for iid in g[split]:
            src = img_path[iid]
            shutil.copy2(src, dest/src.name)

print("Done. Classes:", len(by_class))
print("Output:", OUT.resolve())
