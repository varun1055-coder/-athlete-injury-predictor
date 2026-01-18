"""
Minimal IOU-based tracker to maintain persistent IDs across frames.

This is not as robust as ByteTrack/DeepSORT, but works as a lightweight fallback
and lets us validate the end-to-end pipeline before adding heavier deps.
"""
from __future__ import annotations
from typing import List, Tuple, Dict


def iou(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / (union + 1e-6)


class IOUTracker:
    def __init__(self, iou_thresh: float = 0.3, max_age: int = 10):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.next_id = 1
        self.tracks: Dict[int, Dict] = {}

    def update(self, detections: List[Tuple[int,int,int,int]]) -> Dict[int, Tuple[int,int,int,int]]:
        # Mark all tracks as unmatched
        for tid in list(self.tracks.keys()):
            self.tracks[tid]["matched"] = False

        # Greedy match: for each detection, find best IOU track
        for det in detections:
            best_tid, best_iou = None, 0.0
            for tid, tr in self.tracks.items():
                i = iou(det, tr["bbox"])
                if i > best_iou:
                    best_iou, best_tid = i, tid
            if best_iou >= self.iou_thresh and best_tid is not None:
                # Update existing track
                self.tracks[best_tid]["bbox"] = det
                self.tracks[best_tid]["age"] = 0
                self.tracks[best_tid]["matched"] = True
            else:
                # Create new track
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"bbox": det, "age": 0, "matched": True}

        # Age and remove stale tracks
        for tid in list(self.tracks.keys()):
            if not self.tracks[tid]["matched"]:
                self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.max_age:
                del self.tracks[tid]

        return {tid: tr["bbox"] for tid, tr in self.tracks.items()}
