"""Optional OpenCV example: python -m pip install opencv-python-headless.

Input is explicitly RGB uint8, output HSV/Lab/YCrCb uses OpenCV's uint8
encoding. No image files, display server, or camera are needed for the checks.
"""

import cv2
import numpy as np


def color_views(rgb: np.ndarray) -> dict[str, np.ndarray]:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected RGB uint8 HWC with three channels")
    if min(rgb.shape[:2]) == 0:
        raise ValueError("image must not be empty")
    rgb = np.ascontiguousarray(rgb)
    return {
        "bgr": cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        "hsv": cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV),
        "lab": cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB),
        "ycrcb": cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb),
        "gray": cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
    }


def main() -> None:
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]], dtype=np.uint8)
    result = color_views(rgb)
    np.testing.assert_array_equal(result["bgr"][0, 0], [0, 0, 255])
    np.testing.assert_array_equal(result["hsv"][0, :3, 0], [0, 60, 120])
    np.testing.assert_array_equal(cv2.cvtColor(result["bgr"], cv2.COLOR_BGR2RGB), rgb)
    # Alpha preservation needs a 4-channel permutation, not array[..., ::-1].
    rgba = np.array([[[255, 0, 0, 73]]], dtype=np.uint8)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    np.testing.assert_array_equal(bgra, [[[0, 0, 255, 73]]])
    try:
        color_views(rgb.astype(np.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("unscaled floating-point input was accepted")
    print({"opencv": cv2.__version__, "checks": "passed"})


if __name__ == "__main__":
    main()
