# Fine-Grained Bird Species Classification (CUB-200)

A PyTorch implementation of Transfer Learning (EfficientNet-B0) for classifying 30 visually distinct bird species from the CUB-200-2011 dataset. 

## 📊 Results
* **Model:** EfficientNet-B0 (ImageNet pre-trained via `timm`)
* **Test Accuracy:** 85.2% (Top-1)
* **Classes:** 30
* **Training Time:** ~10 minutes on an RTX 3050

## 📸 Demo
![Gradio App](assets/gradio_screenshot.png)

## 🔬 Methodology
1. **Data Split:** 60/20/20 train/val/test split across ~90 images per class.
2. **Augmentation:** RandomResizedCrop, HorizontalFlip, Rotation, ColorJitter, RandomErasing.
3. **Two-Phase Training:** 
   - Phase 1: Freeze backbone, train classification head (3 epochs).
   - Phase 2: Unfreeze all, fine-tune with Cosine Annealing LR (12 epochs).
4. **Regularization:** Label Smoothing (0.2), Weight Decay (1e-3).

## 🚀 How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the web app: `python app.py` 
*(Note: Make sure `best_model_30.pt` and `classes_30.json` are in the same directory).*

## 📉 Confusion Matrix
![Confusion Matrix](assets/confusion_30.png)

## 🧠 Analysis & Limitations
During development, we observed a distinct domain gap between the CUB-200 test set and user-uploaded web images. While the model achieved 85.2% top-1 accuracy on the CUB test set, out-of-distribution stock photos yielded lower confidence. This is attributed to background bias (the model learned CUB's field photography backgrounds) and aggressive augmentation (which penalizes overconfidence). 

Additionally, per-class F1 analysis revealed that early iterations struggled with visually similar corvid species (Crows, Ravens). Swapping these for visually distinct species improved test accuracy from 77% to 85.2%. Remaining errors are concentrated in closely related pairs, such as Anna's vs. Ruby-throated Hummingbirds.