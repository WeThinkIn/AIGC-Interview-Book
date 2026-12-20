# 1931. 用三种不同颜色为网格涂色

[力扣中国站原题](https://leetcode.cn/problems/painting-a-grid-with-three-different-colors/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

用三种颜色给矩形网格着色，要求上下左右相邻格颜色均不同，求方案数。

## 预先列出合法单列与相容列对

行数最多为五，先枚举所有竖向无相邻同色的单列。若两列每一行的颜色都不同则可相接，按相容关系列出前驱并从左往右更新方案数。

## 为什么成立

当前列的竖向约束已在枚举时满足，与前列的横向约束也由相容性保证。更早的列不会直接影响当前列，因此只需要按最后一列归类并累加所有合法前驱。

## Python 3 实现

```python
from itertools import product


class Solution:
    def colorTheGrid(self, m, n):
        states = [
            p
            for p in product(range(3), repeat=m)
            if all(x != y for x, y in zip(p, p[1:]))
        ]
        ok = [
            [j for j, q in enumerate(states) if all(x != y for x, y in zip(p, q))]
            for p in states
        ]
        dp = [1] * len(states)
        for _ in range(n - 1):
            dp = [sum(dp[j] for j in row) % 1000000007 for row in ok]
        return sum(dp) % 1000000007
```

时间为 O(m·3^m+mS²+nE)，S 为合法列数，E 为相容列对数，辅助空间为 O(mS+E)。

## 边界与验证

只有一列时答案就是合法单列数，第一列的每个合法状态初值为一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划 · 图的着色

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
