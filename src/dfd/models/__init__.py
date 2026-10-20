from dfd.models.clip_backbone import ContiguousMHA, build_visual, patch_attention, set_layernorm_trainable

# Default CLIP ViT-B/16 constructor: contiguous-layout attention; build_backbone(contiguous_attn=False) = stock open_clip.
build_backbone = build_visual

__all__ = ["build_backbone", "build_visual", "ContiguousMHA", "patch_attention", "set_layernorm_trainable"]
