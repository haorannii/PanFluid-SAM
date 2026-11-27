"""Load official DINOv2 and MedSAM checkpoints and run synthetic GPU forwards."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from panfluid_sam.fewshot.protomed_sam import (
    extract_dinov2_features,
    image_to_dinov2_tensor,
    load_dinov2_vitl14,
    load_medsam_vit_b,
    prototype_logits,
    refine_with_medsam,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dinov2-source-dir", type=Path, required=True)
    parser.add_argument("--protosam-source-dir", type=Path, required=True)
    parser.add_argument("--dinov2-checkpoint", type=Path, required=True)
    parser.add_argument("--medsam-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    rng = np.random.default_rng(20261127)
    image = rng.random((512, 512, 3), dtype=np.float32)
    support_mask = torch.zeros((1, 1, 672, 672), dtype=torch.float32, device=device)
    support_mask[:, :, 180:460, 210:490] = 1
    report: dict[str, object] = {"device": str(device)}

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    dino = load_dinov2_vitl14(args.dinov2_source_dir, args.dinov2_checkpoint, device)
    tensor = image_to_dinov2_tensor(image).to(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        support_features = extract_dinov2_features(dino, tensor)
        query_features = extract_dinov2_features(dino, tensor)
        logits, details = prototype_logits(support_features, support_mask, query_features)
    torch.cuda.synchronize(device)
    report["dinov2"] = {
        "feature_shape": list(support_features.shape),
        "logit_shape": list(logits.shape),
        "finite": bool(torch.isfinite(logits).all()),
        "runtime_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
        **details,
    }
    dino.to("cpu")
    del dino, support_features, query_features, logits
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats(device)
    medsam = load_medsam_vit_b(args.protosam_source_dir, args.medsam_checkpoint, device)
    prediction, probability, predicted_iou, runtime = refine_with_medsam(
        medsam, image, [(120, 140, 390, 410)], device
    )
    report["medsam"] = {
        "prediction_shape": list(prediction.shape),
        "probability_finite": bool(np.isfinite(probability).all()),
        "predicted_iou": predicted_iou,
        "runtime_seconds": runtime,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
