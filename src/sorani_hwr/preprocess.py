"""Image reading and preprocessing.

The crop and resize are the same as in training:
1. colour -> grayscale by the per-pixel minimum of the channels (as in the Sorani-HWord grayscale images),
2. tight crop to the ink (Otsu threshold, 3x3 opening, 12 px margin),
3. resize to height 96 with the aspect ratio kept, width capped at 320 px.

Steps added for images from other sources (not part of training): transparent pixels are composited on white,
images whose mean grey value is below 110 (light writing on a dark background) are inverted, and JPEG photos are
turned upright according to their EXIF orientation.
"""
import os

MAX_PIXELS = 50_000_000          # larger images are refused (protects memory)
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(MAX_PIXELS))   # OpenCV refuses larger images when decoding

import cv2  # noqa: E402
import numpy as np  # noqa: E402

H = 96
MAXW = 320
MINW = 96


def to_gray(img):
    """Accepts a gray, gray+alpha, BGR, BGRA (OpenCV) or RGB(A) array of any numeric type; returns uint8 grayscale."""
    img = np.asarray(img)
    if img.dtype == np.uint16:
        img = (img / 257.0).astype(np.uint8)
    elif img.dtype != np.uint8:
        f = img.astype(np.float64)
        if np.isnan(f).all():
            f = np.full(f.shape, 255.0)
        lo, hi = float(np.nanmin(f)), float(np.nanmax(f))
        if hi <= 1.0 and lo >= 0.0:                      # float image scaled 0..1
            f = f * 255.0
        img = np.clip(np.nan_to_num(f, nan=255.0), 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 2:
        g = img
    else:
        if img.shape[2] == 2:                            # gray + alpha
            a = img[:, :, 1].astype(np.float32) / 255.0
            g = img[:, :, 0].astype(np.float32) * a + 255.0 * (1 - a)
        else:
            if img.shape[2] == 4:                        # composite transparent pixels on white
                a = img[:, :, 3:4].astype(np.float32) / 255.0
                img = img[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a)
            g = img[:, :, :3].min(axis=2)
    g = np.clip(g, 0, 255).astype(np.uint8)
    if g.mean() < 110:                                   # light writing on a dark background
        g = 255 - g
    return g


def crop_and_resize(gray, height=H, maxw=MAXW):
    img = gray
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.where(bw > 0)
    if len(xs) > 20:
        p = 12
        y0, y1 = max(ys.min() - p, 0), min(ys.max() + p, img.shape[0])
        x0, x1 = max(xs.min() - p, 0), min(xs.max() + p, img.shape[1])
        img = img[y0:y1, x0:x1]
    h, w = img.shape
    nw = min(max(16, int(round(w * height / h))), maxw)
    return cv2.resize(img, (nw, height), interpolation=cv2.INTER_AREA)


def preprocess(img, height=H, maxw=MAXW):
    """Any image array -> (height, w) uint8 network input, w <= maxw."""
    return crop_and_resize(to_gray(img), height, maxw)


def decode_image_bytes(data):
    """Decodes an image file in memory (PNG, JPEG, BMP, TIFF, WebP, ...).

    Returns an array, or None if the data are empty, cannot be decoded or exceed MAX_PIXELS. JPEG files are
    decoded with their EXIF orientation applied; other formats keep their alpha channel.
    """
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    is_jpeg = data[:3] == b"\xff\xd8\xff"
    try:
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR if is_jpeg else cv2.IMREAD_UNCHANGED)
    except cv2.error:
        return None
    if img is None or img.size == 0 or img.shape[0] * img.shape[1] > MAX_PIXELS:
        return None
    return img


def read_image(path):
    """Reads an image from disk (works with non-ASCII paths on Windows). Returns None if it cannot be read."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8).tobytes()
    except (OSError, ValueError):
        return None
    return decode_image_bytes(data)
