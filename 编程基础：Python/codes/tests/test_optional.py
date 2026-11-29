import importlib.util
import tempfile
import unittest
from pathlib import Path


def available(*names):
    return all(importlib.util.find_spec(name) is not None for name in names)


@unittest.skipUnless(available("numpy", "PIL"), "install images extra")
class NumericalImageTests(unittest.TestCase):
    def test_softmax_stability_and_axis(self):
        import numpy as np

        from interview_python.arrays import softmax

        values = np.array([[10000, 10001, 9999], [-10000, -10000, -10000]])
        result = softmax(values)
        np.testing.assert_allclose(result.sum(axis=1), [1, 1])
        np.testing.assert_allclose(result[1], [1 / 3] * 3)
        self.assertEqual(int(result[0].argmax()), 1)
        self.assertEqual(result.dtype, np.float64)
        for bad in (np.array([float("nan")]), np.empty((1, 0))):
            with self.assertRaises(ValueError):
                softmax(bad)

    def test_blocked_top1_ties_and_boundaries(self):
        import numpy as np

        from interview_python.arrays import blocked_top1

        matrix = np.array([[1, 2], [3, 4], [3, 4], [-1, 0]], dtype=np.float32)
        query = np.array([1, 1], dtype=np.float32)
        for block in (1, 2, 3, 20):
            self.assertEqual(blocked_top1(matrix, query, block_rows=block), (1, 7.0))
        with self.assertRaises(TypeError):
            blocked_top1(matrix, query.astype(np.float64))
        with self.assertRaises(ValueError):
            blocked_top1(matrix[:0], query)

    def test_mmap_matches_reference(self):
        import numpy as np

        from interview_python.arrays import blocked_top1

        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(101, 7)).astype(np.float64)
        query = rng.normal(size=7)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.npy"
            np.save(path, matrix)
            mapped = np.load(path, mmap_mode="r")
            index, score = blocked_top1(mapped, query, block_rows=13)
            expected = matrix @ query
            self.assertEqual(index, int(expected.argmax()))
            self.assertAlmostEqual(score, float(expected[index]), places=12)
            del mapped

    def test_rgba_roundtrip_and_transparency(self):
        import numpy as np
        from PIL import Image

        from interview_python.images import from_chw_float32, has_transparency, to_chw_float32

        array = np.array([[[255, 1, 0, 0], [10, 20, 30, 128]]], dtype=np.uint8)
        image = Image.fromarray(array)
        chw = to_chw_float32(image, keep_alpha=True)
        self.assertTrue(chw.flags.c_contiguous)
        self.assertTrue(has_transparency(image))
        np.testing.assert_array_equal(np.array(from_chw_float32(chw)), array)

    def test_palette_alpha_and_grayscale(self):
        import numpy as np
        from PIL import Image

        from interview_python.images import flatten_alpha, gray_with_alpha, has_transparency

        image = Image.new("P", (1, 1), 0)
        image.info["transparency"] = 0
        self.assertTrue(has_transparency(image))
        self.assertEqual(flatten_alpha(image).getpixel((0, 0)), (255, 255, 255))
        rgba = Image.new("RGBA", (2, 2), (255, 0, 0, 73))
        gray = gray_with_alpha(rgba)
        self.assertEqual(gray.mode, "LA")
        np.testing.assert_array_equal(np.array(gray.getchannel("A")), np.full((2, 2), 73))

    def test_conversion_rejects_invalid_contract(self):
        import numpy as np

        from interview_python.images import from_chw_float32

        for array in (
            np.ones((2, 3, 3)),
            np.full((3, 2, 2), float("nan")),
            np.full((3, 2, 2), 2.0),
        ):
            with self.assertRaises(ValueError):
                from_chw_float32(array)


@unittest.skipUnless(available("fastapi", "httpx", "flask"), "install service extra")
class ServiceTests(unittest.TestCase):
    def test_prediction_validation_and_lifespan(self):
        from fastapi.testclient import TestClient

        from interview_python.service import app

        with TestClient(app) as client:
            self.assertEqual(
                client.post("/predict", json={"text": "中文"}).json()["characters"], 2
            )
            for payload in (
                {"text": ""},
                {"text": " "},
                {"text": 123},
                {"text": "x", "extra": 1},
            ):
                self.assertEqual(client.post("/predict", json=payload).status_code, 422)
        self.assertFalse(hasattr(app.state, "predictor"))

    def test_sse_frames_and_escaping(self):
        from fastapi.testclient import TestClient

        from interview_python.service import app, sse

        self.assertIn('"text":"a\\nb"', sse("delta", {"text": "a\nb"}))
        with self.assertRaises(ValueError):
            sse("bad\nevent", {})
        with TestClient(app) as client:
            response = client.post("/events", json={"text": "hello"})
            self.assertIn("text/event-stream", response.headers["content-type"])
            self.assertIn("event: done", response.text)
            self.assertTrue(response.text.endswith("\n\n"))

    def test_flask_request_contract(self):
        from interview_python.flask_app import create_app

        client = create_app().test_client()
        self.assertEqual(client.post("/predict", json={"text": "abc"}).json["characters"], 3)
        self.assertEqual(client.post("/predict", json={"text": 3}).status_code, 422)
        self.assertEqual(client.post("/predict", data="x").status_code, 415)
        self.assertEqual(client.post("/predict", json={"text": "x" * 20000}).status_code, 413)

    def test_strict_pydantic(self):
        from pydantic import ValidationError

        from interview_python.schemas import SearchArgs

        for value in ("5", True, 0, 51):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                SearchArgs(text="q", top_k=value)


@unittest.skipUnless(available("sqlalchemy", "pandas"), "install data extra")
class DatabaseTests(unittest.TestCase):
    def test_binding_rollback_and_chunks(self):
        from sqlalchemy import create_engine
        from sqlalchemy.exc import IntegrityError

        from interview_python.database import (
            create_schema,
            find_runs,
            insert_runs,
            pandas_chunks,
        )

        engine = create_engine("sqlite://")
        try:
            create_schema(engine)
            label = "x' OR 1=1 --"
            insert_runs(engine, [{"id": 1, "label": label}, {"id": 2, "label": "normal"}])
            self.assertEqual(list(find_runs(engine, label)), [[{"id": 1, "label": label}]])
            with self.assertRaises(IntegrityError):
                insert_runs(
                    engine, [{"id": 3, "label": "rollback"}, {"id": 1, "label": "duplicate"}]
                )
            self.assertEqual(list(find_runs(engine, "rollback")), [])
            self.assertEqual(
                [len(frame) for frame in pandas_chunks(engine, batch_size=1)], [1, 1]
            )
        finally:
            engine.dispose()


@unittest.skipUnless(available("psd_tools", "trimesh", "cairosvg"), "install assets extra")
class AssetTests(unittest.TestCase):
    def test_svg_png_and_mesh_roundtrip(self):
        from PIL import Image

        from interview_python.formats import make_svg, mesh_roundtrip, render_trusted_svg

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_svg(root / "demo.svg")
            render_trusted_svg(root / "demo.svg", root / "demo.png")
            with Image.open(root / "demo.png") as image:
                self.assertEqual(image.size, (200, 100))
            self.assertEqual(mesh_roundtrip(root), (1, 12))

    def test_synthetic_psd_layer_export(self):
        from PIL import Image
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer

        from interview_python.formats import export_psd_layers

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            psd = PSDImage.new("RGB", (8, 8))
            PixelLayer.frompil(Image.new("RGB", (8, 8), "red"), psd, "red")
            psd.save(root / "sample.psd")
            self.assertEqual(export_psd_layers(root / "sample.psd", root / "layers"), 1)


if __name__ == "__main__":
    unittest.main()
