"""YOLOv8 segmentation inference on onnxruntime, with numpy pre/post-processing.

Replaces ``ultralytics`` (and with it torch) for the one thing the app used it
for: running ``kitsumed/yolov8m_seg-speech-bubble``'s published
``model_dynamic.onnx``. Every step mirrors ultralytics 8.4's ``predict`` with
its defaults, so the regions match what the ``.pt`` checkpoint produced:

* letterbox: long side to 640 (``cv2.INTER_LINEAR``), pad each side to a
  multiple of the 32px stride with grey 114, split as ``round(d -/+ 0.1)``;
* class-wise greedy NMS: confidence 0.25, IoU 0.7, at most 300 detections;
* masks: coefficients @ prototypes, bilinear upsample (half-pixel centres) to
  the letterboxed size, logit > 0, cropped to the box; empty masks dropped;
* outlines: external contours, merged into one polygon as ultralytics'
  ``masks2segments(strategy="all")`` does, then mapped back to the page.

This module imports numpy and cv2 at the top, so it is itself imported lazily,
only once a detection is actually needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mangatl.adapters import cpu_session, require
from mangatl.adapters.detect import Detection

np = require("numpy")
cv2 = require("cv2")

if TYPE_CHECKING:
    from pathlib import Path

IMGSZ = 640
STRIDE = 32
PAD_VALUE = 114
CONF_THRES = 0.25
IOU_THRES = 0.7
MAX_DET = 300
MAX_NMS = 30000
# Mask prototypes come out at a quarter of the input resolution.
PROTO_SCALE = 4


def letterbox(image: Any) -> tuple[Any, float, float, int, int]:
    """Resize and pad an HWC uint8 image the way ultralytics' ``LetterBox`` does.

    Returns:
        The padded image, the x and y gains, and the left and top padding.
    """
    h, w = image.shape[:2]
    r = min(IMGSZ / h, IMGSZ / w)
    new_w, new_h = max(round(w * r), 1), max(round(h * r), 1)
    dw, dh = (IMGSZ - new_w) % STRIDE / 2, (IMGSZ - new_h) % STRIDE / 2
    if (w, h) != (new_w, new_h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    image = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3
    )
    return image, new_w / w, new_h / h, left, top


def nms(boxes: Any, scores: Any, iou_thres: float) -> list[int]:
    """Greedy NMS, as ``torchvision.ops.nms``: drop boxes with IoU > threshold."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort(kind="stable")[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        iw = (np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])).clip(0)
        ih = (np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])).clip(0)
        inter = iw * ih
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thres]
    return keep


def _bilinear_axis(n: int) -> tuple[Any, Any, Any]:
    """Sample indices and weights for a 4x half-pixel-centre bilinear upsample."""
    src = ((np.arange(n, dtype=np.float32) + 0.5) / PROTO_SCALE - 0.5).clip(0, None)
    lo = src.astype(np.int64)
    hi = np.minimum(lo + 1, n // PROTO_SCALE - 1)
    return lo, hi, (src - lo).astype(np.float32)


def box_masks(protos: Any, coeffs: Any, boxes: Any, shape: tuple[int, int]) -> list[Any]:
    """Binary masks for each box, as box-local crops at the letterboxed size.

    Equivalent to ultralytics' ``process_mask(..., upsample=True)``, but only
    the pixels inside each box are ever upsampled.

    Returns:
        One ``(x1, y1, crop)`` per box; ``crop`` is a uint8 0/1 array.
    """
    c, mh, mw = protos.shape
    h, w = shape
    logits = (coeffs @ protos.reshape(c, -1)).reshape(-1, mh, mw)
    xlo, xhi, xf = _bilinear_axis(w)
    ylo, yhi, yf = _bilinear_axis(h)
    out = []
    for logit, box in zip(logits, boxes, strict=True):
        # crop_mask keeps column r when x1 <= r < x2, i.e. ceil(x1) <= r < ceil(x2).
        bx1, by1, bx2, by2 = (int(v) for v in np.ceil(box))
        bx1, bx2 = min(max(bx1, 0), w), min(max(bx2, 0), w)
        by1, by2 = min(max(by1, 0), h), min(max(by2, 0), h)
        ys, xs = slice(by1, by2), slice(bx1, bx2)
        rows = logit[ylo[ys]] * (1 - yf[ys, None]) + logit[yhi[ys]] * yf[ys, None]
        crop = rows[:, xlo[xs]] * (1 - xf[xs]) + rows[:, xhi[xs]] * xf[xs]
        out.append((bx1, by1, (crop > 0).astype(np.uint8)))
    return out


def _min_index(a: Any, b: Any) -> tuple[int, int]:
    """Indices of the closest pair of points between two outlines."""
    dist = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmin(dist, axis=None), dist.shape)
    return int(i), int(j)


def merge_segments(segments: list[Any]) -> Any:
    """Join several outlines into one, as ultralytics' ``merge_multi_segment``."""
    segs = [np.asarray(s).reshape(-1, 2) for s in segments]
    idx_list: list[list[int]] = [[] for _ in segs]
    for i in range(1, len(segs)):
        a, b = _min_index(segs[i - 1], segs[i])
        idx_list[i - 1].append(a)
        idx_list[i].append(b)
    merged = []
    last = len(idx_list) - 1
    for i, ends in enumerate(idx_list):
        idx = ends
        if len(idx) == 2 and idx[0] > idx[1]:  # noqa: PLR2004 -- a middle segment: entry and exit
            idx = [len(segs[i]) - 1 - x for x in idx]
            segs[i] = segs[i][::-1, :]
        segs[i] = np.roll(segs[i], -idx[0], axis=0)
        segs[i] = np.concatenate([segs[i], segs[i][:1]])
        if i in {0, last}:
            merged.append(segs[i])
        else:
            merged.append(segs[i][: idx[1] - idx[0] + 1])
    for i in range(last, -1, -1):
        if i not in {0, last}:
            idx = idx_list[i]
            merged.append(segs[i][abs(idx[1] - idx[0]) :])
    return np.concatenate(merged)


def outline(mask: Any) -> Any:
    """External contour(s) of a binary mask as one (N, 2) float32 polygon."""
    # OpenCV pads with a zero border internally, so tracing a box-local crop
    # gives the same outline as tracing the full-size mask it was cut from.
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return np.zeros((0, 2), dtype=np.float32)
    if len(contours) > 1:
        return merge_segments([c.reshape(-1, 2) for c in contours]).astype(np.float32)
    return contours[0].reshape(-1, 2).astype(np.float32)


class YoloSeg:
    """A YOLOv8-seg ONNX model: ``model(path) -> list[Detection]``."""

    def __init__(self, session: Any) -> None:
        """Wrap an onnxruntime session whose input is ``images``."""
        self._session = session

    def __call__(self, image_path: Path) -> list[Detection]:
        """Detect on one page image, in page pixel coordinates."""
        raw = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            msg = f"cannot decode image: {image_path}"
            raise RuntimeError(msg)
        return self.detect_bgr(raw)

    def detect_bgr(self, raw: Any) -> list[Detection]:
        """Detect on an HWC uint8 BGR array."""
        page_h, page_w = raw.shape[:2]
        image, gain_x, gain_y, left, top = letterbox(raw)
        tensor = image[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        preds, protos = self._session.run(None, {"images": np.ascontiguousarray(tensor)})
        pred = preds[0].T  # (N, 4 + nc + 32)
        nc = pred.shape[1] - 4 - protos.shape[1]
        cls = pred[:, 4 : 4 + nc]
        conf, label = cls.max(1), cls.argmax(1)
        pick = conf > CONF_THRES
        pred, conf, label = pred[pick], conf[pick], label[pick]
        if len(pred) > MAX_NMS:
            top_k = conf.argsort(kind="stable")[::-1][:MAX_NMS]
            pred, conf, label = pred[top_k], conf[top_k], label[top_k]
        xy, wh = pred[:, :2], pred[:, 2:4] / 2
        boxes = np.concatenate([xy - wh, xy + wh], 1)
        keep = nms(boxes + label[:, None] * 7680.0, conf, IOU_THRES)[:MAX_DET]
        boxes, conf, coeffs = boxes[keep], conf[keep], pred[keep, 4 + nc :]
        masks = box_masks(protos[0], coeffs, boxes, image.shape[:2])

        def to_page(pts: Any) -> Any:
            pts = pts.astype(np.float64)
            pts[:, 0] = ((pts[:, 0] - left) / gain_x).clip(0, page_w)
            pts[:, 1] = ((pts[:, 1] - top) / gain_y).clip(0, page_h)
            return pts

        found = []
        for box, score, (mx, my, crop) in zip(boxes, conf, masks, strict=True):
            if not crop.any():  # ultralytics drops predictions whose mask is empty
                continue
            poly = outline(crop) + np.float32((mx, my))
            x0, y0, x1, y1 = (float(v) for v in to_page(box.reshape(2, 2)).reshape(-1))
            found.append(
                Detection(
                    xyxy=(x0, y0, x1, y1),
                    conf=float(score),
                    polygon=tuple((float(x), float(y)) for x, y in to_page(poly)),
                )
            )
        return found


def load_yolo_seg(weights: Path) -> YoloSeg:
    """Open a YOLOv8-seg ``.onnx`` export on the CPU provider."""
    return YoloSeg(cpu_session(str(weights)))
