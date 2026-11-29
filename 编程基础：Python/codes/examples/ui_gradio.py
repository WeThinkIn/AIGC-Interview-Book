"""Run after installing the ui extra; no public share link is created."""

import gradio as gr


def count_characters(text: str) -> int:
    if not text or len(text) > 2048:
        raise gr.Error("请输入 1～2048 个字符")
    return len(text)


if __name__ == "__main__":
    demo = gr.Interface(count_characters, inputs="text", outputs="number", title="字符数演示")
    demo.queue(max_size=16, default_concurrency_limit=2)
    demo.launch(server_name="127.0.0.1", share=False)
