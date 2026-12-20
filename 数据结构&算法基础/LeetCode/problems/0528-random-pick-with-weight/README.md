# 528. 按权重随机选择

[力扣中国站原题](https://leetcode.cn/problems/random-pick-with-weight/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/random-pick-with-weight/submissions/764053868/)已核对 57/57 个用例。运行时间 54 ms，击败 **73.04%**，内存 24.4 MB，击败 28.53%。 [查看同语言对比](../../官方判题.md)

按照各下标权重占总权重的比例随机返回下标。

## 把每个权重映射到等概率整数区间

计算累计权重，在从零到总权重减一的整数中均匀抽取一个，再查找第一个严格大于该整数的累计权重。

## 为什么成立

第 i 个区间包含的整数数量正好等于该项权重。每个整数被抽中的概率相同，落入各区间的概率就与对应权重成正比。

## Python 3 实现

```python
from itertools import accumulate
from random import randrange
from bisect import bisect_right


class Solution:
    def __init__(self, w):
        self.ends = list(accumulate(w))

    def pickIndex(self):
        return bisect_right(self.ends, randrange(self.ends[-1]))
```

时间为 初始化 O(n)，抽样 O(log n)，辅助空间为 O(n)。

## 边界与验证

使用从零开始的半开区间，二分要查严格大于抽样值的端点。整数抽样避免浮点端点舍入。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
