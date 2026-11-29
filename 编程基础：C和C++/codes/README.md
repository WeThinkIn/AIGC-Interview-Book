# C/C++ 配套代码

代码围绕对象生命周期、边界处理、并发与 ABI 构建。核心层采用 C17/C++17，不依赖第三方 C++ 库；现代标准示例独立探测并运行。所有检查在 Release 下仍然有效，不依赖会被 `NDEBUG` 关闭的 assert。

## 内容与对应问答

| 源码 | 验证内容 | 正文入口 |
|---|---|---|
| [foundations.cpp](./examples/foundations.cpp) | 数组类型、初始化、视图、值类别 | [基础篇](../C和C++基础知识高频考点.md#q-010) |
| [layout.cpp](./examples/layout.cpp) | sizeof、alignof、offsetof 的本机事实 | [进阶篇](../C和C++进阶知识高频考点.md#q-001) |
| [lifetime.cpp](./examples/lifetime.cpp) | 构造失败后的成员逆序清理 | [RAII](../C和C++基础知识高频考点.md#q-049) |
| [ownership.cpp](./examples/ownership.cpp) | unique/shared/weak 所有权与转发 | [所有权](../C和C++进阶知识高频考点.md#q-002) |
| [polymorphism.cpp](./examples/polymorphism.cpp) | 覆盖、动态分派、RTTI、虚析构 | [多态](../C和C++进阶知识高频考点.md#q-020) |
| [byte_ops.c](./src/byte_ops.c) | 容量检查、重叠移动、尺寸乘法、大端编码 | [字节复制](../C和C++实战及经典考点.md#q-015) |
| [lru_cache.hpp](./include/interview/lru_cache.hpp) | 一次查找、splice、零容量、分配失败回滚 | [LRU](../C和C++实战及经典考点.md#q-014) |
| [bounded_queue.hpp](./include/interview/bounded_queue.hpp) | 固定容量、背压、关闭、排空、移动类型 | [并发队列](../C和C++进阶知识高频考点.md#q-052) |
| [numeric.hpp](./include/interview/numeric.hpp) | 零向量、非有限数和极值归一化 | [浮点数](../C和C++基础知识高频考点.md#q-011) |
| [publication.cpp](./examples/publication.cpp) / [snapshot.cpp](./examples/snapshot.cpp) | acquire/release 与共享快照保活 | [内存模型](../C和C++进阶知识高频考点.md#q-055) |
| [c_api.h](./include/interview/c_api.h) / [c_api.cpp](./src/c_api.cpp) | 版本化 C ABI、状态码、容量与释放协议 | [SDK](../C和C++实战及经典考点.md#q-017) |
| [plugin_host.cpp](./examples/plugin_host.cpp) / [ctypes_demo.py](./examples/ctypes_demo.py) | 动态加载、先销毁后卸载、Python 调用 | [插件](../C和C++实战及经典考点.md#q-018) |

## 构建与验证

需要 CMake 3.20+、C17/C++17 工具链和 Python 3。下面从 `codes` 目录运行；构建目录使用仓库外路径，避免提交二进制、调试符号和缓存。

```bash
python verify.py --build-root /tmp/aigc-cpp-build --mode release
python verify.py --build-root /tmp/aigc-cpp-build --mode asan
python verify.py --build-root /tmp/aigc-cpp-build --mode tsan
```

在本工作空间激活 `/opt/anaconda3/envs/codex-docx`，或使用其中的 Python/CMake。ASan/UBSan 和 TSan 使用独立构建目录，工具支持范围依平台而异；TSan 验证队列、单次发布和共享快照。POSIX 动态装载示例只在 UNIX 目标构建，不声称已经验证 Windows 装载路径。

核心测试覆盖：LRU 与独立参考模型的 100,000 次随机操作；逐项枚举小缓冲区的重叠方向、长度和边界；60,000 条并发任务恰好处理一次；队列关闭及排空；零容量、内存分配失败、非有限数与极端浮点；C/C++/Python ABI 错误与成功路径。测试通过的范围由实际测试代码定义，不能代替任意输入下的完整形式化证明。

## 现代标准示例

| 文件 | 标准 | 核心检查 |
|---|---|---|
| [arena.cpp](./modern/arena.cpp) | C++17 | pmr 对象先析构、资源后回收；上游分配计数 |
| [views.cpp](./modern/views.cpp) | C++20 | concepts、ranges 和 span 的借用边界 |
| [cancellation.cpp](./modern/cancellation.cpp) | C++20 | stop_token、可取消等待与 join |
| [coroutine.cpp](./modern/coroutine.cpp) | C++20 | 同步生成器的挂起、提前销毁和异常传播 |
| [expected_parse.cpp](./modern/expected_parse.cpp) | C++23 | 显式解析错误与数值范围 |
| [tensor_view.cpp](./modern/tensor_view.cpp) | C++23 | mdspan 行列布局映射 |
| [checked_c23.c](./modern/checked_c23.c) | C23 | ckd_add / ckd_mul 的成功与溢出 |

CMake 的 `capabilities.txt` 和每项 `probe_*.log` 记录实际工具链支持；不支持的项目不会伪装为通过。要对全部现代示例做严格验证，可使用已安装的新工具链：

```bash
python modern/verify.py --output /tmp/aigc-cpp-modern --cxx clang++ --cc clang
```

本轮另用 Zig 0.15.2 附带的 Clang 20/libc++ 验证，可通过已安装的 `ziglang` Python 包复现：

```bash
python modern/verify.py --output /tmp/aigc-cpp-modern-zig --zig
```

脚本对该工具链显式关闭 `_LIBCPP_ENABLE_CXX17_REMOVED_UNEXPECTED_FUNCTIONS`，避免其兼容函数与 C++23 `std::unexpected` 类型冲突；这是验证驱动适配，不修改标准示例。不要混用该工具链的标准库头文件与另一套不兼容的二进制库。

## 性能与契约

```bash
python benchmarks/run.py \
  --executable /tmp/aigc-cpp-build/release/benchmark_interview \
  --output /tmp/aigc-cpp-benchmark
```

基准使用相同随机输入、一轮预热和七轮交替顺序测量，校验结果并保留原始记录。[性能记录](./PERFORMANCE.md) 说明本机负载、实现差异和实测范围。请在无并行编译与 sanitizer 的发布构建中运行。

LRU 的 get 返回借用指针，在对应条目被淘汰或缓存销毁后失效；容器不内建并发保护。队列 push 按值接收，调用进入时已取得参数，关闭后失败返回会销毁这一参数；队列所有访问线程结束后才能析构。字节复制只检查显式容量，调用方仍要提供有效且按契约不重叠的范围。C ABI 示例执行 CPU 缩放，输出范围必须与输入不重叠，不是完整模型后端。

这些实现优先守住语义，再减少已识别的分配、复制和锁内工作。没有任何有限基准能证明“全部硬件与负载下全球最快”；成熟 libc 和标准容器仍是必须对标的基线。
