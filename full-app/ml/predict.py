"""
Inference wrapper for the trained skin disease model.
Loads models/skin_disease.pt and returns disease probabilities.
"""
import io
import os
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from ml.model import CLASSES, SkinDiseaseNet

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / 'models' / 'skin_disease.pt'

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class Predictor:
    def __init__(self, model_path=None):
        self.model_path = Path(model_path or os.getenv(
            'SKIN_MODEL_PATH', DEFAULT_MODEL_PATH))
        self.model = None
        self.classes = CLASSES
        if self.model_path.is_file():
            self._load()

    def _load(self):
        checkpoint = torch.load(self.model_path, map_location='cpu',
                                weights_only=True)
        self.classes = checkpoint.get('classes', CLASSES)
        self.model = SkinDiseaseNet(num_classes=len(self.classes))
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()
        self._loaded_mtime = self.model_path.stat().st_mtime

    @property
    def available(self):
        return self.model is not None

    def _maybe_reload(self):
        """Hot-reload weights if the checkpoint file was updated (e.g. training finished)."""
        if not self.model_path.is_file():
            return
        if self.model is None or self.model_path.stat().st_mtime != getattr(
                self, '_loaded_mtime', None):
            try:
                self._load()
            except Exception:
                pass

    def predict(self, image_bytes: bytes) -> list:
        """Return [(class_name, probability), ...] sorted descending."""
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        return self.predict_pil(image)

    def predict_pil(self, image: Image.Image) -> list:
        self._maybe_reload()
        if self.model is None:
            raise RuntimeError(f'No trained model at {self.model_path}')
        image = image.convert('RGB')
        with torch.inference_mode():
            logits = self.model(PREPROCESS(image).unsqueeze(0))
            probs = torch.softmax(logits, dim=1)[0].tolist()
        ranked = sorted(zip(self.classes, probs),
                        key=lambda t: t[1], reverse=True)
        return [(c, float(p)) for c, p in ranked]
