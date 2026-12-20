# 441. 排列硬币

[力扣中国站原题](https://leetcode.cn/problems/arranging-coins/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/arranging-coins/submissions/764049533/)已核对 1336/1336 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 11.48%。 [查看同语言对比](../../官方判题.md)

逐行依次放一枚、两枚、三枚硬币，求 n 枚硬币能放满多少行。

## 求三角数不等式的整数根

填满 k 行需要 k(k+1)/2 枚，把不等式配方得到 (2k+1)²≤8n+1，直接取整数平方根。

## 为什么成立

左侧随非负整数 k 严格递增，满足条件的最大 k 即为正根向下取整。先对根号取整再做整除不改变最终结果。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def arrangeCoins(self, n):
        return (isqrt(8 * n + 1) - 1) // 2
```

时间为 O(1)，按定宽整数计，辅助空间为 O(1)。

## 边界与验证

使用整数平方根避免在恰好放满时因浮点误差少算一行。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
