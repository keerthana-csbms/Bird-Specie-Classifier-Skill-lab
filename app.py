import sys
import time

# 1. COMPATIBILITY FALLBACK
try:
    import orjson
except ImportError:
    import json
    import types

    fake_orjson = types.ModuleType("orjson")
    fake_orjson.dumps = lambda obj, **kwargs: json.dumps(obj).encode("utf-8")
    fake_orjson.loads = json.loads
    fake_orjson.OPT_NON_STR_KEYS = 0
    fake_orjson.OPT_SERIALIZE_NUMPY = 0
    fake_orjson.JSONDecodeError = json.JSONDecodeError
    fake_orjson.JSONEncodeError = TypeError
    sys.modules["orjson"] = fake_orjson

import gradio as gr

# 2. LOAD THE TRAINED MODEL
import torch
import timm
from PIL import Image
from torchvision import transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_ckpt = torch.load("best_model_30.pt", map_location=DEVICE, weights_only=False)
CLASSES = _ckpt["classes"]

_model = timm.create_model("efficientnet_b0", num_classes=len(CLASSES))
_model.load_state_dict(_ckpt["state_dict"])
_model.eval().to(DEVICE)

_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# 3. PREDICT FUNCTION
@torch.no_grad()
def predict(uploaded_image):
    if uploaded_image is None:
        return {"Please upload an image": 1.0}

    x = _tf(uploaded_image.convert("RGB")).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(_model(x), dim=1)[0]
    top = probs.topk(3)

    return {
        CLASSES[i].replace("_", " "): float(p)
        for p, i in zip(top.values, top.indices)
    }

# 4. THE GRADIO UI
app = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a Bird Photo"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Species"),
    title="Bird Species Classifier",
    description="Upload a photo of a bird to identify its species.",
)

if __name__ == "__main__":
    app.launch()
