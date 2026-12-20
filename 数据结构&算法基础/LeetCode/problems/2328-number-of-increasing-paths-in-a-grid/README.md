# 2328. 网格图中递增路径的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-increasing-paths-in-a-grid/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

可从任何格子出发沿四邻方向走，只许走到更大值，求所有非空递增路径的数量。

## 从局部最小值出发，按拓扑顺序累计路径数

从较小格向较大邻居连边，统计每格的入度。每个格子先计一条单点路径，从零入度格出发，将已有路径数传给较大的邻居。每个邻居收到所有前驱的贡献后再入队。

## 为什么成立

任一多格递增路径都能按倒数第二个格子唯一分类，它的值必然更小。沿边数值严格上升，因此不会成环。入度减为零时所有更小前驱都已经贡献了路径数，最后按末格相加就得到全局总数。

## Python 3 实现

```python
class Solution:
    def countPaths(self, grid):
        m, n = len(grid), len(grid[0])
        indeg = [bytearray(n) for _ in range(m)]
        dp = [[1] * n for _ in range(m)]
        q = []
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                degree = (
                    (i > 0 and grid[i - 1][j] < x)
                    + (j > 0 and row[j - 1] < x)
                    + (i + 1 < m and grid[i + 1][j] < x)
                    + (j + 1 < n and row[j + 1] < x)
                )
                if degree:
                    indeg[i][j] = degree
                else:
                    q.append((i, j))
        total = 0
        mod = 1000000007
        for i, j in q:
            x = grid[i][j]
            ways = dp[i][j] % mod
            total += ways
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= a < m and 0 <= b < n and grid[a][b] > x:
                    dp[a][b] += ways
                    indeg[a][b] -= 1
                    if not indeg[a][b]:
                        q.append((a, b))
        return total % mod
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

相等值之间不能转移，所有格子相等时只有单点路径。迭代计算避免长路径带来的递归深度问题。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
