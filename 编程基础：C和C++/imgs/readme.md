# C/C++ 配图

正文使用 2400×1350 的轻量阅读版，每张图片均检查文字、关系和灰度可读性。

- `layout.png`：按明确 ABI 示例条件绘制的结构体布局图，源自本板块解释与 `codes/examples/layout.cpp`，属于可复现的本地绘图。
- `ownership.png`：独占、共享与观察关系，依据 C++ 所有权规则设计，MatPool `GPT-Image-2.6-Sunburst` 原生 3840×2160 生成后制作阅读版。
- `queue.png`：有界队列关闭、排空与退出，依据 `codes/include/interview/bounded_queue.hpp` 的实际状态协议设计，同一 MatPool 模型原生 3840×2160 生成后制作阅读版。

两张模型配图实际使用 `quality=high`，不是 xhigh。图片是教学机制示意，不是论文实验结果；控制块关系不表示固定 ABI 内存偏移，队列排空也不代表所有已取走任务已完成。
