# 2304. 网格中的最小路径代价

[力扣中国站原题](https://leetcode.cn/problems/minimum-path-cost-in-a-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

从第一行任意位置开始，每步去下一行任意格子，需要支付格子值与跨行费用，求到末行的最小代价。

## 从最后一行向上合并最短路径代价

以末行格子值作为初始代价。对上一行中值为 x 的格子，枚举下一行列号，把相应移动费用与该列已知的最优后缀代价相加，取最小后补上 x。

## 为什么成立

每条路径第一步都选定下一行的某一列，之后只需要该列对应的最优后续路径。逐行反推即可算出每个可能起点的最优值，最后在起点间取最小。

## Python 3 实现

```python
class Solution:
    def minPathCost(self, grid, moveCost):
        dp = grid[-1][:]
        for i in range(len(grid) - 2, -1, -1):
            dp = [x + min(c + y for c, y in zip(moveCost[x], dp)) for x in grid[i]]
        return min(dp)
```

时间为 O(mn²)，辅助空间为 O(n)。

## 边界与验证

移动费用表的行由当前格子的值索引，列由下一格列号索引。末行无需支付移出费用。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
