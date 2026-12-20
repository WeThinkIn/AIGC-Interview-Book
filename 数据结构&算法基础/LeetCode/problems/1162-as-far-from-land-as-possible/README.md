# 1162. 地图分析

[力扣中国站原题](https://leetcode.cn/problems/as-far-from-land-as-possible/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

对每个海洋格找最近陆地，返回这些最短曼哈顿距离里的最大值。

## 同时从所有陆地格扩散

把全部陆地放入第零层队列。每轮扩展到未访问的四邻海洋格，入队即原地标记，记录最后一层的距离。

## 为什么成立

等步长的多源广度优先搜索按到最近起点的距离递增访问各格，所以最后一层对应离所有陆地最远的海洋格。

## Python 3 实现

```python
class Solution:
    def maxDistance(self, grid):
        n = len(grid)
        q = [(i, j) for i, row in enumerate(grid) for j, x in enumerate(row) if x]
        if not q or len(q) == n * n:
            return -1
        d = -1
        while q:
            d += 1
            nxt = []
            for i, j in q:
                for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a < n and 0 <= b < n and not grid[a][b]:
                        grid[a][b] = 1
                        nxt.append((a, b))
            q = nxt
        return d
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

没有陆地或没有海洋都无法构成所求距离，返回负一。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
