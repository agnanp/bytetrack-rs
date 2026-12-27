"""Run YOLOv9 ONNX + bytetrack_rs on a video without PyTorch."""

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

# Ensure Linux ld.so can locate onnxruntime/capi/*.so for CUDAExecutionProvider.
_ort_spec = importlib.util.find_spec("onnxruntime")
if _ort_spec and _ort_spec.origin and not os.environ.get("_ORT_CAPI_BOUND"):
    _capi = str(Path(_ort_spec.origin).parent / "capi")
    _ld = os.environ.get("LD_LIBRARY_PATH", "")
    if _capi not in _ld.split(":"):
        os.environ["LD_LIBRARY_PATH"] = f"{_capi}:{_ld}" if _ld else _capi
        os.environ["_ORT_CAPI_BOUND"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])

import cv2
import numpy as np
import onnxruntime as ort

from bytetrack_rs import BYTETracker


def letterbox(img: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(blob, 0), scale, (pad_w, pad_h)


def postprocess(
    output: np.ndarray,
    scale: float,
    pad: tuple[int, int],
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    person_only: bool = True,
) -> np.ndarray:
    # output: (1, 84, 8400) -> (8400, 84)
    preds = output[0].T
    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    if person_only:
        scores = class_scores[:, 0]
    else:
        scores = class_scores.max(axis=1)

    mask = scores > conf_thresh
    if not np.any(mask):
        return np.empty((0, 5), dtype=np.float32)

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]

    # Convert cx, cy, w, h -> x1, y1, x2, y2 in original image coords
    x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5 - pad[0]) / scale
    y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5 - pad[1]) / scale
    x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5 - pad[0]) / scale
    y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5 - pad[1]) / scale

    # OpenCV NMS expects [x, y, w, h]
    nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_thresh, iou_thresh)
    if len(indices) == 0:
        return np.empty((0, 5), dtype=np.float32)

    idx = np.asarray(indices).reshape(-1)
    return np.stack([x1[idx], y1[idx], x2[idx], y2[idx], scores[idx]], axis=1).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="videos/sample.mp4")
    parser.add_argument("--model", default="model/v9-m.onnx")
    parser.add_argument("--output", default="videos/sample_tracked.mp4")
    parser.add_argument("--max-frames", type=int, default=0, help="0 = full video")
    parser.add_argument("--all-classes", action="store_true")
    args = parser.parse_args()

    session = ort.InferenceSession(
        args.model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    print(f"ONNX Runtime active providers: {session.get_providers()}")
    input_name = session.get_inputs()[0].name

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = Path(args.output)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open output video: {out_path}")

    tracker = BYTETracker(
        track_thresh=0.5,
        track_buffer=30,
        match_thresh=0.8,
        frame_rate=int(round(fps)),
    )

    frames = 0
    ort_ms = 0.0
    track_ms = 0.0
    unique_ids: set[int] = set()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1

        blob, scale, pad = letterbox(frame, 640)
        t0 = time.perf_counter()
        output = session.run(None, {input_name: blob})[0]
        ort_ms += (time.perf_counter() - t0) * 1000.0

        dets = postprocess(output, scale, pad, person_only=not args.all_classes)

        t1 = time.perf_counter()
        tracks = tracker.update(dets)
        track_ms += (time.perf_counter() - t1) * 1000.0

        for trk in tracks:
            unique_ids.add(trk.track_id)
            x1, y1, x2, y2 = [int(v) for v in trk.tlbr]
            color = ((trk.track_id * 37) % 255, (trk.track_id * 17) % 255, (trk.track_id * 29) % 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"ID:{trk.track_id} ({trk.score:.2f})",
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        writer.write(frame)
        if args.max_frames > 0 and frames >= args.max_frames:
            break

    cap.release()
    writer.release()

    print(f"Processed {frames} frames -> {out_path}")
    print(f"Unique track IDs: {sorted(unique_ids)} (total {len(unique_ids)})")
    if frames > 0:
        print(f"Avg ONNX inference: {ort_ms / frames:.2f} ms/frame")
        print(f"Avg bytetrack_rs:   {track_ms / frames:.4f} ms/frame")


if __name__ == "__main__":
    main()
