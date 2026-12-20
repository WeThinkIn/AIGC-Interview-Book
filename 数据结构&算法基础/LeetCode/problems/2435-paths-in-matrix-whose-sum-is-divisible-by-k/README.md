# 2435. 矩阵中和能被 K 整除的路径

[力扣中国站原题](https://leetcode.cn/problems/paths-in-matrix-whose-sum-is-divisible-by-k/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

从左上只向右或下走到右下，统计路径元素和能被 k 整除的方案数。

## 按路径和的余数滚动转移并循环移位

保存每列上一个已处理格子中各余数的路径数。先合并上面和左边同余数的计数，再按当前值除以 k 的余数把整行状态循环右移。选择较短的边作为滚动数组宽度。

## 为什么成立

每条非空路径的上一步方向唯一，将两个来源的同余数计数相加不会重复。加上当前格子后余数统一增加一个固定值，按模循环移位正好实现该映射。

## Python 3 实现

```python
class Solution:
    def numberOfPaths(self, grid, k):
        mod = 1000000007
        m, n = len(grid), len(grid[0])
        if k == 1:
            from math import comb

            return comb(m + n - 2, m - 1) % mod
        if n > m:
            rows = zip(*grid)
            n = m
        else:
            rows = grid
        dp = [[0] * k for _ in range(n + 1)]
        dp[1][0] = 1
        for row in rows:
            for j, x in enumerate(row, 1):
                values = [(a + b) % mod for a, b in zip(dp[j - 1], dp[j])]
                r = x % k
                dp[j] = values[-r:] + values[:-r] if r else values
        return dp[n][0]
```

时间为 O(mnk)，辅助空间为 O(k min(m,n))。

## 边界与验证

在起点前只放一条和为零的空路径。k 为一时所有路径都合格，可直接计算组合数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
