# 598. 区间加法 II

[力扣中国站原题](https://leetcode.cn/problems/range-addition-ii/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/range-addition-ii/submissions/764149084/)已核对 69/69 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.2 MB，击败 53.10%。 [查看同语言对比](../../官方判题.md)

每次给左上角矩形统一加一，求最后最大值有多少个位置。

## 求共享左上角的矩形交集

分别收缩行数和列数的上限，最终两者相乘就是所有操作覆盖到的公共面积。

## 为什么成立

每次操作都包含左上角，最大值等于操作总数。只有同时属于所有操作矩形的位置才能达到最大值，交集的边界就是两个方向的各自最小值。

## Python 3 实现

```python
class Solution:
    def maxCount(self, m, n, ops):
        for a, b in ops:
            if a < m:
                m = a
            if b < n:
                n = b
        return m * n
```

时间为 O(k)，k 为操作数，辅助空间为 O(1)。

## 边界与验证

没有操作时整个矩阵都为零，用原行列数初始化自然覆盖这种情况。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
