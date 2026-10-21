from dfd.models.clip_backbone import ContiguousMHA, build_visual, patch_attention, set_layernorm_trainable

# Default CLIP ViT-B/16 constructor: contiguous-layout attention; build_backbone(contiguous_attn=False) = stock open_clip.
build_backbone = build_visual
from dfd.models.classifier import VideoClassifier, build_classifier  # noqa: E402

__all__ = ["build_backbone", "build_visual", "ContiguousMHA", "patch_attention", "set_layernorm_trainable", "VideoClassifier", "build_classifier"]
