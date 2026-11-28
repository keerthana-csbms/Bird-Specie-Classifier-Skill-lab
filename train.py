# train.py
import os, time, json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm

# ----------------------------- config -----------------------------
DATA_DIR   = Path("dataset")          # contains train/, val/, test/
OUT_CKPT   = Path("best_model.pt")
OUT_META   = Path("classes.json")
NUM_WORKERS = 0 if os.name == "nt" else 4   # Windows-safe default
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH   = 32
IMG     = 224
EPOCHS_HEAD = 3     # phase 1: frozen backbone
EPOCHS_FT   = 12      # phase 2: full fine-tune
LR_HEAD = 1e-3; LR_FT = 1e-4; WD = 1e-3

# ----------------------------- data -------------------------------
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    transforms.RandomErasing(p=0.25),
])
eval_tf = transforms.Compose([
    transforms.Resize(int(IMG*1.14)),
    transforms.CenterCrop(IMG),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def make_loaders():
    train_ds = datasets.ImageFolder(DATA_DIR/"train", train_tf)
    val_ds   = datasets.ImageFolder(DATA_DIR/"val",   eval_tf)
    test_ds  = datasets.ImageFolder(DATA_DIR/"test",  eval_tf)
    assert train_ds.classes == val_ds.classes == test_ds.classes, \
        "Class mismatch across splits — check your folder names!"
    loaders = {
        "train": DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                            num_workers=NUM_WORKERS, pin_memory=True),
        "val":   DataLoader(val_ds,   batch_size=BATCH, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True),
        "test":  DataLoader(test_ds,  batch_size=BATCH, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True),
    }
    return loaders, train_ds.classes

# ----------------------------- train ------------------------------
def run_epoch(model, dl, loss_fn, opt=None):
    train = opt is not None
    model.train() if train else model.eval()
    tot = correct = 0
    loss_sum = 0.0
    with torch.set_grad_enabled(train):
        for x, y in dl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            loss_sum += loss.item() * y.size(0)
            correct  += (logits.argmax(1) == y).sum().item()
            tot      += y.size(0)
    return loss_sum / tot, correct / tot

def main():
    print(f"Device: {DEVICE}")
    loaders, classes = make_loaders()
    print(f"Classes ({len(classes)}):", classes)
    print(f"Sizes: train={len(loaders['train'].dataset)} "
          f"val={len(loaders['val'].dataset)} "
          f"test={len(loaders['test'].dataset)}")

    model = timm.create_model("efficientnet_b0", pretrained=True,
                              num_classes=len(classes)).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.2)

    # ---- Phase 1: frozen backbone, train classifier head ----
    for p in model.parameters(): p.requires_grad = False
    for p in model.get_classifier().parameters(): p.requires_grad = True
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR_HEAD)

    best_acc = 0.0
    for e in range(EPOCHS_HEAD):
        t0 = time.time()
        tl, ta = run_epoch(model, loaders["train"], loss_fn, opt)
        vl, va = run_epoch(model, loaders["val"],   loss_fn)
        print(f"[head] ep{e}  train loss={tl:.3f} acc={ta:.3f} | "
              f"val loss={vl:.3f} acc={va:.3f}  ({time.time()-t0:.0f}s)")
        if va > best_acc:
            best_acc = va
            torch.save({"state_dict": model.state_dict(), "classes": classes}, OUT_CKPT)

    # ---- Phase 2: unfreeze, low LR, cosine schedule ----
    for p in model.parameters(): p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=LR_FT, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_FT)

    for e in range(EPOCHS_FT):
        t0 = time.time()
        tl, ta = run_epoch(model, loaders["train"], loss_fn, opt)
        vl, va = run_epoch(model, loaders["val"],   loss_fn)
        sched.step()
        print(f"[ft]   ep{e}  train loss={tl:.3f} acc={ta:.3f} | "
              f"val loss={vl:.3f} acc={va:.3f}  ({time.time()-t0:.0f}s)")
        if va > best_acc:
            best_acc = va
            torch.save({"state_dict": model.state_dict(), "classes": classes}, OUT_CKPT)
            print(f"   ↳ saved new best (val={va:.3f})")

    # ---- Final test on best checkpoint ----
    ckpt = torch.load(OUT_CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    tl, ta = run_epoch(model, loaders["test"], loss_fn)
    print(f"\nBEST val acc = {best_acc:.3f}")
    print(f"TEST acc     = {ta:.3f}  (loss={tl:.3f})")

    OUT_META.write_text(json.dumps(classes, indent=2))
    print(f"Saved {OUT_CKPT} and {OUT_META}")

if __name__ == "__main__":
    main()
