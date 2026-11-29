"""Pillow/NumPy conversions: explicit channels, alpha, dtype and ownership."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps


def load_rgba(path: Path) -> Image.Image:
    """Decode and detach from the file; apply EXIF orientation to pixel layout."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGBA")


def has_transparency(image: Image.Image) -> bool:
    """Palette transparency and LA are handled by conversion, not mode guessing."""
    return image.convert("RGBA").getchannel("A").getextrema()[0] < 255


def gray_with_alpha(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    gray = rgba.convert("L")
    gray.putalpha(rgba.getchannel("A"))
    return gray


def flatten_alpha(
    image: Image.Image, background: tuple[int, int, int] = (255, 255, 255)
) -> Image.Image:
    """Composite in Pillow's 8-bit channel space; not a linear-light renderer."""
    rgba = image.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (*background, 255))
    return Image.alpha_composite(canvas, rgba).convert("RGB")


def to_chw_float32(image: Image.Image, *, keep_alpha: bool = False) -> NDArray[np.float32]:
    """Return owned, contiguous CHW float32 in [0, 1]; RGB or RGBA by contract."""
    array = np.array(image.convert("RGBA" if keep_alpha else "RGB"), dtype=np.float32)
    array *= np.float32(1 / 255)
    return np.ascontiguousarray(array.transpose(2, 0, 1))


def from_chw_float32(array: NDArray) -> Image.Image:
    """Convert finite 1/3/4-channel data in [0,1] by rounding to uint8."""
    values = np.asarray(array)
    if values.ndim != 3 or values.shape[0] not in (1, 3, 4) or min(values.shape[1:]) == 0:
        raise ValueError("expected nonempty CHW with 1, 3, or 4 channels")
    if not np.issubdtype(values.dtype, np.floating):
        raise TypeError("expected floating-point values")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("expected finite values in [0,1]")
    hwc = np.rint(values.transpose(1, 2, 0) * 255).astype(np.uint8)
    return Image.fromarray(hwc[..., 0] if values.shape[0] == 1 else hwc)
