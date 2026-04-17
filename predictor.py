import math
from pathlib import Path

import torch
from cog import BasePredictor, Input, Path as CogPath
from PIL import Image
from transformers import AutoModel, AutoProcessor

PROCESSOR_NAME = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
MODEL_NAME = "yuvalkirstain/PickScore_v1"
MAX_LENGTH = 77
WEIGHTS_DIR = Path("weights")


class Predictor(BasePredictor):
    def setup(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(
            PROCESSOR_NAME,
            cache_dir=WEIGHTS_DIR,
            local_files_only=True,
        )
        model_kwargs = {
            "cache_dir": WEIGHTS_DIR,
            "local_files_only": True,
        }
        if device == "cuda":
            model_kwargs["torch_dtype"] = torch.float16
        self.model = AutoModel.from_pretrained(MODEL_NAME, **model_kwargs).eval().to(device)
        self.device = self.model.device
        self.dtype = next(self.model.parameters()).dtype

    def predict(
        self,
        prompt: str = Input(description="Prompt used to evaluate the candidate images."),
        image_1: CogPath = Input(description="First candidate image."),
        image_2: CogPath = Input(description="Second candidate image."),
        image_3: CogPath | None = Input(default=None, description="Optional third candidate image."),
        image_4: CogPath | None = Input(default=None, description="Optional fourth candidate image."),
        image_5: CogPath | None = Input(default=None, description="Optional fifth candidate image."),
        image_6: CogPath | None = Input(default=None, description="Optional sixth candidate image."),
        image_7: CogPath | None = Input(default=None, description="Optional seventh candidate image."),
        image_8: CogPath | None = Input(default=None, description="Optional eighth candidate image."),
    ) -> dict:
        images = [
            self._load_image(image_path)
            for image_path in (image_1, image_2, image_3, image_4, image_5, image_6, image_7, image_8)
            if image_path
        ]

        image_inputs = self.processor(
            images=images,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        text_inputs = self.processor(
            text=prompt,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        image_inputs = {
            "pixel_values": image_inputs["pixel_values"].to(device=self.device, dtype=self.dtype),
        }
        text_inputs = {
            key: value.to(self.device)
            for key, value in text_inputs.items()
        }

        with torch.inference_mode():
            image_embeddings = self.model.get_image_features(**image_inputs)
            image_embeddings = image_embeddings / torch.norm(image_embeddings, dim=-1, keepdim=True)

            text_embeddings = self.model.get_text_features(**text_inputs)
            text_embeddings = text_embeddings / torch.norm(text_embeddings, dim=-1, keepdim=True)

            raw_scores = self.model.logit_scale.exp() * (text_embeddings @ image_embeddings.T)[0]
            probabilities = torch.softmax(raw_scores, dim=-1)

        scores = [float(score) for score in raw_scores.detach().float().cpu().tolist()]
        probs = [float(prob) for prob in probabilities.detach().float().cpu().tolist()]
        best_index = max(range(len(scores)), key=scores.__getitem__)

        return {
            "scores": [self._round(value) for value in scores],
            "probabilities": [self._round(value) for value in probs],
            "best_index": best_index,
            "image_count": len(images),
        }

    @staticmethod
    def _load_image(image_path: CogPath) -> Image.Image:
        with Image.open(image_path) as image:
            return image.convert("RGB")

    @staticmethod
    def _round(value: float) -> float:
        return round(value, 6) if math.isfinite(value) else value
