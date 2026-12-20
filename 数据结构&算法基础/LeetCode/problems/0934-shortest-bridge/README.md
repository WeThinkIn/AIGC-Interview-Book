# 934. 最短的桥

[力扣中国站原题](https://leetcode.cn/problems/shortest-bridge/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

网格有两座岛，求最少将多少水格变成陆地才能使它们连通。

## 从整座岛同时向外扩展

先标出第一座岛中的全部格子，再把这些格子作为同一起点层，用广度优先搜索逐圈扩展到水域。

## 为什么成立

扩展一层正好要经过一个新水格，首次接触未标记陆地时，经过的水格最少。任何可行桥都包含一条这样的连接路径。

## Python 3 实现

```python
class Solution:
    def shortestBridge(self, grid):
        n = len(grid)
        seed = next(
            (i, j) for i, row in enumerate(grid) for j, x in enumerate(row) if x
        )
        q = [seed]
        grid[seed[0]][seed[1]] = 2

        def around(i, j):
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < n and 0 <= b < n:
                    yield a, b

        for i, j in q:
            for a, b in around(i, j):
                if grid[a][b] == 1:
                    grid[a][b] = 2
                    q.append((a, b))
        dist = 0
        while q:
            layer = []
            for i, j in q:
                for a, b in around(i, j):
                    if grid[a][b] == 1:
                        return dist
                    if grid[a][b] == 0:
                        grid[a][b] = 2
                        layer.append((a, b))
            q = layer
            dist += 1
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

只按上下左右连通。到达第二座岛不需要再翻转格子，直接返回已经扩展的层数。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
