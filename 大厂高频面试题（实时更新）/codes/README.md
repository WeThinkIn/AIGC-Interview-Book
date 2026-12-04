# 配套代码与验证

这里的代码服务于问答中的机制推导与边界检查。算法实现给出明确的输入约定，数值示例与独立公式、枚举结果或 PyTorch 基线对照；它们不构成生产系统的完整实现，也不声称在所有硬件和负载上性能最优。

## 运行环境

建议使用 Python 3.11，数值验证的兼容组合为 NumPy 1.26.4、PyTorch 2.2.2 与 Pillow 11.3.0。旧版 PyTorch 与 NumPy 2 的数组桥接可能不兼容，应在独立环境中安装匹配版本。Java 示例使用 JDK 21；JavaScript 示例使用支持原生 ESM 与 `node:test` 的 Node.js。

在本目录运行：

```bash
python -m unittest discover -v
node --test test_async_scheduler.mjs test_stream_events.mjs
node frontend_semantics.mjs
mkdir -p /tmp/highfreq-java-classes
javac -d /tmp/highfreq-java-classes KeyedExecutor.java TestKeyedExecutor.java
java -cp /tmp/highfreq-java-classes TestKeyedExecutor
```

`web_demo.html` 可直接在浏览器打开，检查添加、搜索、完成状态和窄屏布局。

## 示例入口

| 主题 | 实现 | 主要验证 |
|---|---|---|
| 注意力与 RoPE | [attention_math.py](attention_math.py)、[online_attention.py](online_attention.py) | 掩码、因果边界、在线 Softmax、数值一致性 |
| 优化、反向传播和概率 | [adamw_reference.py](adamw_reference.py)、[numeric_primitives.py](numeric_primitives.py) | 更新公式、有限差分、KL 支持集与张量布局 |
| 策略目标 | [policy_losses.py](policy_losses.py)、[rl_objectives.py](rl_objectives.py) | 概率方向、裁剪、mask 与梯度 |
| 稀疏专家与扩散 | [sparse_moe.py](sparse_moe.py)、[diffusion_math.py](diffusion_math.py) | 路由、合并、参数梯度与采样边界 |
| 数组、字符串和图 | [closure_algorithms.py](closure_algorithms.py)、[interview_algorithms.py](interview_algorithms.py)、[array_states.py](array_states.py) | 朴素解枚举对照、并列、零值与非法输入 |
| 动态规划与回溯 | [dynamic_programming.py](dynamic_programming.py)、[backtracking_algorithms.py](backtracking_algorithms.py)、[sequence_planning.py](sequence_planning.py) | 状态定义、迭代顺序与复杂度 |
| 链表与树 | [string_and_links.py](string_and_links.py)、[tree_algorithms.py](tree_algorithms.py)、[linked_reordering.py](linked_reordering.py) | 节点身份、连接不变与深链 |
| 图像差异 | [image_difference.py](image_difference.py) | uint8 回绕、空差异、阈值与坐标 |
| 并发与限流 | [KeyedExecutor.java](KeyedExecutor.java)、[sliding_window.py](sliding_window.py)、[async_scheduler.mjs](async_scheduler.mjs) | 同 key FIFO、拒绝、取消、边界时刻与并发上限 |
| 流式协议 | [stream_events.mjs](stream_events.mjs) | UTF-8 分块、事件恢复与重复处理 |
| 前端语言与页面 | [frontend_semantics.mjs](frontend_semantics.mjs)、[web_demo.html](web_demo.html) | 作用域、this、输入处理与可访问交互 |

以 `test_` 开头的文件记录具体反例与对照，不依赖远程模型或付费 API。数值测试运行在 CPU；GPU 吞吐、分布式通信和生产流量需要在目标部署条件下另外测量。
