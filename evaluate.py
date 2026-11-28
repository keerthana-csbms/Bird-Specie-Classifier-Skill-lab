# evaluate.py
import sys
import torch
import timm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Setup arguments
CKPT = sys.argv[1] if len(sys.argv) > 1 else "best_model_30.pt"
OUT  = sys.argv[2] if len(sys.argv) > 2 else "confusion_30.png"
DATA = "dataset" if "30" in CKPT else "dataset200"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading {CKPT} on {DEVICE} using {DATA}...")

# Load model
ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
classes = ckpt["classes"]
model = timm.create_model("efficientnet_b0", num_classes=len(classes))
model.load_state_dict(ckpt["state_dict"])
model.eval().to(DEVICE)

# Load data
tf = transforms.Compose([
    transforms.Resize(256), 
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
dl = DataLoader(datasets.ImageFolder(f"{DATA}/test", tf), batch_size=32, num_workers=0)

# Run evaluation
yt, yp = [], []
with torch.no_grad():
    for x, y in dl:
        yp.extend(model(x.to(DEVICE)).argmax(1).cpu().numpy())
        yt.extend(y.numpy())

# Print report
print("\nClassification Report:\n")
print(classification_report(yt, yp, target_names=classes, digits=3, zero_division=0))

# Save confusion matrix
cm = confusion_matrix(yt, yp)
plt.figure(figsize=(12, 12))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks(range(len(classes)), classes, rotation=90, fontsize=8)
plt.yticks(range(len(classes)), classes, fontsize=8)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(OUT, dpi=150)
print(f"\n✅ Saved confusion matrix to {OUT}")
