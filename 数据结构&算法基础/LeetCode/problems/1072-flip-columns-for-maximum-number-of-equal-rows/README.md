# 1072. 按列翻转得到最大值等行数

[力扣中国站原题](https://leetcode.cn/problems/flip-columns-for-maximum-number-of-equal-rows/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

可任意翻转若干整列，求最多能让多少行内部的所有元素相同。

## 按与首位的异或结果归类

把每行中与首位相同的位置记零，不同的位置记一。统计这种规范表示出现次数的最大值。

## 为什么成立

同一组列翻转能使两行都变成常量行，当且仅当两行完全相同或逐位互补。以首位归一化后，恰好把这两种情况放入同一组。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def maxEqualRowsAfterFlips(self, matrix):
        counts = Counter(tuple(x ^ row[0] for x in row) for row in matrix)
        return max(counts.values())
```

时间为 期望 O(mn)，辅助空间为 O(mn)。

## 边界与验证

最终一行可全为零，另一行可全为一，行与行的结果不必相同。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
