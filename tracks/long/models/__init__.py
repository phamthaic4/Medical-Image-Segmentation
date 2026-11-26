from .segformer import build_segformer


def build_model(name: str, **kw):
    if name not in {"segformer_b2_pre", "segformer_b2_scratch"}:
        raise ValueError(f"Model not implemented here: {name}")
    return build_segformer(pretrained=name == "segformer_b2_pre", **kw)
