import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def crop_perspective(image, corners):
    if image is None or corners is None:
        return None
    pts = np.asarray(corners, dtype=np.float32)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        return None
    tl, tr, br, bl = pts
    width = int(max(np.linalg.norm(br-bl), np.linalg.norm(tr-tl)))
    height = int(max(np.linalg.norm(tr-br), np.linalg.norm(tl-bl)))
    if width < 2 or height < 2:
        return None
    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    result = cv2.warpPerspective(np.asarray(image.convert("RGB")), matrix, (width, height))
    return Image.fromarray(result)


def auto_enhance(image):
    """Conservative automatic enhancement; returns a new image, never edits input."""
    rgb = np.asarray(image.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    # Mild CLAHE avoids the aggressive global contrast often caused by simple equalization.
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    corrected = cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2RGB)
    # Mild colour and sharpening adjustment.
    result = Image.fromarray(corrected)
    result = ImageEnhance.Color(result).enhance(1.04)
    result = result.filter(ImageFilter.UnsharpMask(radius=1.2, percent=65, threshold=4))
    return result


def apply_adjustments(image, values):
    """Apply all manual controls from the immutable enhancement base."""
    result = image.copy().convert("RGB")
    brightness = float(values.get("brightness", 0))
    contrast = float(values.get("contrast", 0))
    saturation = float(values.get("saturation", 0))
    sharpness = float(values.get("sharpness", 0))
    warmth = float(values.get("warmth", 0))
    exposure = float(values.get("exposure", 0))
    denoise = int(max(0, min(10, round(float(values.get("denoise", 0))))))

    # Sliders are centred at zero. Positive and negative values are deliberately bounded.
    result = ImageEnhance.Brightness(result).enhance(max(0.05, 1 + brightness / 100))
    result = ImageEnhance.Contrast(result).enhance(max(0.05, 1 + contrast / 100))
    result = ImageEnhance.Color(result).enhance(max(0, 1 + saturation / 100))
    result = ImageEnhance.Sharpness(result).enhance(max(0, 1 + sharpness / 100))

    if exposure:
        factor = 2 ** (exposure / 100)
        arr = np.asarray(result).astype(np.float32) * factor
        result = Image.fromarray(np.uint8(np.clip(arr, 0, 255)))

    if warmth:
        arr = np.asarray(result).astype(np.float32)
        amount = warmth * 0.35
        arr[:, :, 0] += amount
        arr[:, :, 2] -= amount
        result = Image.fromarray(np.uint8(np.clip(arr, 0, 255)))

    if denoise:
        arr = cv2.fastNlMeansDenoisingColored(
            np.asarray(result), None, denoise * 1.2, denoise * 1.2, 7, 21
        )
        result = Image.fromarray(arr)

    return result
