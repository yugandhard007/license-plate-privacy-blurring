"""Human review is required for all predictions, including empty frames."""
from pathlib import Path


def review_target(out, index, source, detections):
    directory = "detected" if detections else "no-detections"
    # Preserve subfolder collisions and repeated video frames with a sequence number.
    return Path(out) / directory / f"{index:06d}-{Path(source).stem}.png"
