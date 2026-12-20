# 1594. 矩阵的最大非负积

[力扣中国站原题](https://leetcode.cn/problems/maximum-non-negative-product-in-a-matrix/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

从矩阵左上只向右或向下到达右下，求最大非负路径乘积，若无则返回负一。

## 同时维护路径乘积的最小值和最大值

逐格合并上方和左方路径的两个乘积极值，再乘当前格的值。乘负数时将大小关系反转。

## 为什么成立

当前格乘数固定，乘法对前驱乘积单调递增或递减，故新的最大值和最小值一定由前驱极值产生。保留二者可覆盖后续负数的翻转。

## Python 3 实现

```python
class Solution:
    def maxProductPath(self, grid):
        n = len(grid[0])
        dp = [None] * n
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if not i and not j:
                    dp[j] = (v, v)
                    continue
                prev = []
                if i:
                    prev.extend(dp[j])
                if j:
                    prev.extend(dp[j - 1])
                a, b = min(prev) * v, max(prev) * v
                dp[j] = (a, b) if a <= b else (b, a)
        x = dp[-1][1]
        return x % 1000000007 if x >= 0 else -1
```

时间为 O(mn) 次整数运算，辅助空间为 O(n)。

## 边界与验证

零属于非负数。乘积必须按完整整数比较，直到到达终点才取模。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
