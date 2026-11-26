"""Binary SegFormer-B2: ImageNet encoder or identical random architecture."""
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


class SegFormerWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        logits = self.m(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_segformer(pretrained=True, checkpoint="nvidia/mit-b2"):
    # Explicit B2 settings: default SegformerConfig is B0, not B2.
    config = SegformerConfig(
        depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512],
        decoder_hidden_size=768, num_labels=1,
        id2label={0: "polyp"}, label2id={"polyp": 0},
    )
    if pretrained:
        model, info = SegformerForSemanticSegmentation.from_pretrained(
            checkpoint, config=config, output_loading_info=True,
        )
        missing_encoder = [key for key in info["missing_keys"] if key.startswith("segformer.")]
        if missing_encoder:
            raise RuntimeError(f"Pretrained encoder weights missing: {missing_encoder}")
    else:
        model = SegformerForSemanticSegmentation(config)
    return SegFormerWrapper(model)
