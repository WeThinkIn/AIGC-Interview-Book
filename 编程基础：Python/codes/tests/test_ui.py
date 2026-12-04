import importlib.util
import runpy
import unittest
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(importlib.util.find_spec("gradio"), "install ui extra")
class GradioTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_interface_and_validation(self):
        import gradio as gr

        namespace = runpy.run_path(str(EXAMPLES / "ui_gradio.py"), run_name="example_test")
        function = namespace["count_characters"]
        self.assertEqual(function("中文"), 2)
        with self.assertRaises(gr.Error):
            function("")
        demo = gr.Interface(function, inputs="text", outputs="number")
        try:
            demo.queue(max_size=16, default_concurrency_limit=2)
            self.assertIsNotNone(demo.config)
        finally:
            demo.close()


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "install ui extra")
class StreamlitTests(unittest.TestCase):
    def test_form_submission_and_session_state(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(EXAMPLES / "ui_streamlit.py")).run()
        self.assertEqual(len(app.exception), 0)
        app.text_area[0].set_value("中文")
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "2")
        app.run()
        self.assertEqual(app.metric[0].value, "2")


if __name__ == "__main__":
    unittest.main()
