#!/usr/bin/env python3
"""YOLO preprocessing / postprocessing utilities, extracted for the demo.

Provides letterbox, postprocess (NMS), and scale_boxes, reimplemented in
NumPy to mirror the Ultralytics inference path with no ultralytics import.
"""

import cv2
import numpy as np

_MAX_WH = 7680
_MAX_NMS = 30000


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), auto=False, stride=32):
    """Resize and pad image to new_shape with stride alignment.

    Preserves aspect ratio and pads the short side; returns
    (padded_img, scale, (pad_w, pad_h)) for use by scale_boxes.
    """
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    new_unpad = (round(shape[1] * r), round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def _xywh2xyxy(x):
    """Convert (cx, cy, w, h) -> (x1, y1, x2, y2). Operates on the last dim."""
    y = np.empty_like(x)
    xy = x[..., :2]
    wh = x[..., 2:4] / 2
    y[..., 0:2] = xy - wh
    y[..., 2:4] = xy + wh
    return y


def _nms(boxes, scores, iou_thres):
    """Greedy NMS matching torchvision semantics; returns kept indices."""
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        w = np.clip(xx2 - xx1, 0.0, None)
        h = np.clip(yy2 - yy1, 0.0, None)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thres]
    return np.asarray(keep, dtype=np.int64)


def postprocess(predictions, conf_thres=0.25, iou_thres=0.45, max_det=300):
    """Apply class-aware NMS to raw YOLO output.

    Accepts (batch, 4+nc, num_boxes) or (4+nc, num_boxes) numpy/torch input
    and returns a list of (N, 6) [x1,y1,x2,y2,conf,cls] arrays per image in
    the padded network input coordinate space.
    """
    assert 0 <= conf_thres <= 1, f"Invalid conf_thres {conf_thres}"
    assert 0 <= iou_thres <= 1, f"Invalid iou_thres {iou_thres}"

    pred = predictions
    if hasattr(pred, "detach"):
        pred = pred.detach()
    if hasattr(pred, "cpu"):
        pred = pred.cpu()
    pred = np.asarray(pred, dtype=np.float32)
    if pred.ndim == 2:
        pred = pred[None]

    bs = pred.shape[0]
    nc = pred.shape[1] - 4
    outputs = []
    for xi in range(bs):
        x = pred[xi].transpose(1, 0)
        box = _xywh2xyxy(x[:, :4])
        cls = x[:, 4:4 + nc]
        conf = cls.max(axis=1)
        j = cls.argmax(axis=1)

        keep = conf > conf_thres
        box, conf, j = box[keep], conf[keep], j[keep]
        if box.shape[0] == 0:
            outputs.append(np.zeros((0, 6), dtype=np.float32))
            continue

        if conf.shape[0] > _MAX_NMS:
            top = conf.argsort()[::-1][:_MAX_NMS]
            box, conf, j = box[top], conf[top], j[top]

        boxes_off = box + (j.astype(np.float32) * _MAX_WH)[:, None]
        idx = _nms(boxes_off, conf, iou_thres)[:max_det]
        out = np.concatenate(
            [box[idx], conf[idx, None], j[idx, None].astype(np.float32)], axis=1)
        outputs.append(out.astype(np.float32))
    return outputs


def scale_boxes(boxes, pad, scale, orig_shape):
    """Rescale boxes from padded network space back to original image coords.

    Inverse of letterbox: subtract the (pad_w, pad_h) offsets, divide by
    scale, and clip to the original image bounds. Returns a copy of boxes.
    """
    boxes = np.array(boxes, dtype=np.float32, copy=True)
    if boxes.shape[0] == 0:
        return boxes
    pad_w, pad_h = pad
    boxes[..., 0] -= pad_w
    boxes[..., 1] -= pad_h
    boxes[..., 2] -= pad_w
    boxes[..., 3] -= pad_h
    boxes[..., :4] /= scale
    h, w = orig_shape[:2]
    boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, w)
    boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, h)
    return boxes
