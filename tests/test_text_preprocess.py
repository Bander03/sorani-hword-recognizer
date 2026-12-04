import cv2
import numpy as np

from conftest import synthetic_word
from sorani_hwr.preprocess import H, MAXW, decode_image_bytes, preprocess, read_image, to_gray
from sorani_hwr.text import normalize, to_standard


def test_normalisation():
    assert normalize("كتێب ي") == "کتێبی"
    assert normalize("هەولێر") == "ھەولێر"
    assert normalize("كتابٌ") == "کتاب"                  # diacritics removed
    assert normalize("نوو‌سین") == "نووسین"          # zero-width non-joiner removed
    assert to_standard(normalize("هەولێر")) == "هەولێر"
    assert to_standard(normalize("جوانکیله")) == "جوانکیلە"    # word-final heh shown as the vowel ە


def test_preprocess_shape_and_crop():
    out = preprocess(synthetic_word())
    assert out.shape[0] == H and 16 <= out.shape[1] <= MAXW and out.dtype == np.uint8
    assert out.min() < 100 and out.max() > 200


def test_colour_alpha_float_and_two_channel():
    rgb = np.full((20, 20, 3), 255, np.uint8)
    rgb[5:10, 5:10] = (255, 255, 40)                     # one dark channel (coloured ink) -> minimum 40
    g = to_gray(rgb)
    assert g[7, 7] == 40 and g[0, 0] == 255
    assert to_gray(np.zeros((10, 10, 4), np.uint8)).min() == 255      # fully transparent -> white
    f = np.ones((10, 10), np.float32)
    f[2:4, 2:4] = 0.1
    gf = to_gray(f)                                      # float image scaled 0..1
    assert gf[0, 0] == 255 and gf[3, 3] == 25
    ga = np.dstack([np.full((10, 10), 50, np.uint8), np.zeros((10, 10), np.uint8)])
    assert to_gray(ga).min() == 255                      # gray + alpha, fully transparent -> white


def test_decode_rejects_empty_and_garbage():
    assert decode_image_bytes(b"") is None
    assert decode_image_bytes(b"not an image at all") is None


def test_read_image_missing_file(tmp_path):
    assert read_image(tmp_path / "nope.png") is None


def test_jpeg_exif_orientation_is_applied():
    img = np.full((40, 100, 3), 255, np.uint8)
    img[10:30, 10:20] = 0
    ok, buf = cv2.imencode(".jpg", img)
    data = bytearray(buf.tobytes())
    # insert an APP1 EXIF segment with Orientation = 6 (rotate 90 degrees clockwise) after SOI
    tiff = (b"MM\x00\x2a\x00\x00\x00\x08" + b"\x00\x01" + b"\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00"
            + b"\x00\x00\x00\x00")
    payload = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    data = bytes(data[:2]) + app1 + bytes(data[2:])
    out = decode_image_bytes(data)
    assert out is not None and out.shape[:2] == (100, 40)     # turned upright: height and width swapped
