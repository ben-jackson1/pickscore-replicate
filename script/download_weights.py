from pathlib import Path

from transformers import AutoModel, AutoProcessor

PROCESSOR_NAME = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
MODEL_NAME = "yuvalkirstain/PickScore_v1"
WEIGHTS_DIR = Path("weights")


def main() -> None:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    AutoProcessor.from_pretrained(PROCESSOR_NAME, cache_dir=WEIGHTS_DIR)
    AutoModel.from_pretrained(MODEL_NAME, cache_dir=WEIGHTS_DIR)


if __name__ == "__main__":
    main()
