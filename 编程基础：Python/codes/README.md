# Python 配套代码

核心代码要求 Python 3.11+，仅依赖标准库。图像、服务、数据库和资产示例采用可选依赖；不会在导入时下载模型、连接远程数据库或启动 Web 服务。正文里的短片段也保存在[正文示例摘录](正文示例摘录.md)，其中带业务占位函数的片段明确作为协议示意。

在本目录执行：

```bash
python -m venv .venv
# 激活环境后
python -m pip install -e '.[images,service,data,assets]'
python -m unittest discover -s tests -v
python examples/language_semantics.py
python examples/agent_tools.py
python -m interview_python.processes
```

| 代码 | 解决的问题 | 关键契约 |
|---|---|---|
| [records.py](src/interview_python/records.py) | JSONL、批处理、文本切片 | 限制单行字节数；拒绝重复键和非有限数字；字符切片不冒充 token 切片 |
| [algorithms.py](src/interview_python/algorithms.py) | 稳定 Top-K | 同分按输入顺序；有限分数；小 K 或流式输入用堆；已知长度且 K 较大时切换排序 |
| [files.py](src/interview_python/files.py) | 原子替换 JSON 文件 | 同目录临时文件；失败清理；明确 fsync 与原子可见性的差异 |
| [pipeline.py](src/interview_python/pipeline.py) | 有界异步流水线 | 双有界队列；固定 worker；结果按完成顺序写入；失败取消同组任务 |
| [retries.py](src/interview_python/retries.py) | 截止时间与重试 | 总预算包括排队与退避；只重试显式瞬时错误；调用方声明幂等 |
| [registry.py](src/interview_python/registry.py) | 工具注册与分派 | 启动时注册后冻结；参数先校验；不执行任意字符串 |
| [arrays.py](src/interview_python/arrays.py) | 稳定 softmax、分块内积检索 | 明确形状、dtype、有限值；保留内存预算与数值误差边界 |
| [images.py](src/interview_python/images.py) | 透明度与图像互转 | 明确 RGB/RGBA、CHW/HWC、值域、内存所有权 |
| [service.py](src/interview_python/service.py) | FastAPI 生命周期与 SSE | 确定性字符计数替身；无真实模型与外部请求 |
| [flask_app.py](src/interview_python/flask_app.py) | Flask 应用工厂 | 请求大小限制与同一数据校验契约 |
| [database.py](src/interview_python/database.py) | 参数化 SQL 与分块读取 | 事务负责提交/回滚；连接作用域覆盖流式消费 |
| [formats.py](src/interview_python/formats.py) | SVG、PSD、GLB/OBJ | 可信输入示例；保留格式能力边界；不覆盖输入 |
| [现代语法示例](examples/modern314/features.py) | t-string、注解、多解释器、队列关闭 | Python 3.14+，需独立运行 |
| [3.15 示例](examples/modern315/features.py) | lazy import、sentinel、frozendict | Python 3.15+，不可用旧解释器解析 |
| [PyTorch 示例](examples/torch_semantics.py) | clone/detach/梯度与存储 | CPU 语义检查；CUDA 指标仅在设备可用时读取 |
| [OpenCV 颜色示例](examples/opencv_colors.py) | RGB/BGR、HSV、Lab、YCrCb 与 Alpha | 输入固定为 RGB uint8；不同颜色表示的数值编码不混用 |
| [外部存储适配器](examples/external_storage.py) | MySQL、Redis | 必须由调用方传入连接信息，不内置凭据 |

服务示例可用 `uvicorn interview_python.service:app` 启动，Uvicorn 需单独安装。Flask 开发调试可用 `flask --app interview_python.flask_app:create_app run`；开发服务器不承担生产部署职责。Gradio 与 Streamlit 示例在安装 `.[ui]` 后分别运行 [ui_gradio.py](examples/ui_gradio.py) 与 [ui_streamlit.py](examples/ui_streamlit.py)。

新语法示例应交给对应解释器：

```bash
python3.15 examples/modern314/features.py
python3.15 examples/modern315/features.py
python3.15t examples/modern314/features.py
```

这些示例不承诺某个实现对所有硬件与负载最快。优化先保持结果等价，再比较时间、峰值内存与吞吐；正式的验证范围与可复现实测记录见[验证与性能报告](验证与性能报告.md)。

Python 3.11 在非 UTF-8 locale 下对含中文路径的 editable build 可能失败；应先配置本机可用的 UTF-8 locale（本次 macOS 验证使用 `LC_ALL=en_US.UTF-8`），或从 wheel 安装。PyTorch 示例需额外安装相容的 torch/NumPy 组合；主验证环境不为旧版 torch 降级 NumPy。OpenCV 示例可单独安装 `opencv-python-headless`；已安装兼容 `opencv-python` 的环境也可运行，避免同时安装多个提供 cv2 命名空间的发行包。

