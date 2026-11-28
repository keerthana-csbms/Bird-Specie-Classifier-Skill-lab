# diagnose.py
import torch, timm, json
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load("best_model.pt", map_location=DEVICE, weights_only=False)
classes = ckpt["classes"]
model = timm.create_model("efficientnet_b0", num_classes=len(classes))
model.load_state_dict(ckpt["state_dict"]); model.eval().to(DEVICE)

tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
dl = DataLoader(datasets.ImageFolder("dataset/test", tf), batch_size=32, num_workers=0)

yt, yp = [], []
with torch.no_grad():
    for x, y in dl:
        yp.extend(model(x.to(DEVICE)).argmax(1).cpu().numpy()); yt.extend(y.numpy())

print(classification_report(yt, yp, target_names=classes, digits=2, zero_division=0))
