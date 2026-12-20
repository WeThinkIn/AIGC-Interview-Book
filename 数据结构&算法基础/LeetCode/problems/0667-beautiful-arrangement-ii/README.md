# 667. 优美的排列 II

[力扣中国站原题](https://leetcode.cn/problems/beautiful-arrangement-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/beautiful-arrangement-ii/submissions/764152011/)已核对 70/70 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.8 MB，击败 56.52%。 [查看同语言对比](../../官方判题.md)

构造一到 n 的排列，使相邻绝对差恰有 k 种。

## 先交替取两端，再补齐递增后缀

在前 k+1 个整数中交替取最小和最大值，再把剩余数字按升序写到末尾。

## 为什么成立

前半部分的相邻差正好从 k 降到一，已经覆盖所有目标值。后缀内部差为一，衔接处的差也在一到 k 内，因此不会引入新的差值。

## Python 3 实现

```python
class Solution:
    def constructArray(self, n, k):
        out = []
        i, j = 1, k + 1
        while i <= j:
            out.append(i)
            if i < j:
                out.append(j)
            i += 1
            j -= 1
        out.extend(range(k + 2, n + 1))
        return out
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

两端指针相遇时只取一次。k 等于 n−1 时全部数字都在交替段中。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
