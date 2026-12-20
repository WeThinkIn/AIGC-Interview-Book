# 1568. 使陆地分离的最少天数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-days-to-disconnect-island/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

每天能把一格陆地改成水，求使陆地不再恰好形成一个岛的最少天数。

## 迭代深度优先搜索找岛屿的割点

先排除空岛和单格岛。对陆地做一次深度优先搜索并维护子树能回到的最早发现时间。若未访问完所有陆地则已经分离，否则判断是否存在割点。

## 为什么成立

非根节点有孩子子树无法绕过它回到更早祖先时是割点，根则需至少两个搜索树孩子。没有割点的连通岛，最上行最左的陆地最多只有两个邻居，去掉它们即可孤立该格。仅两格时可全部去掉。

## Python 3 实现

```python
class Solution:
    def minDays(self, grid):
        m, n = len(grid), len(grid[0])
        land = {(i, j) for i, row in enumerate(grid) for j, x in enumerate(row) if x}
        if not land:
            return 0
        if len(land) == 1:
            return 1
        start = next(iter(land))
        dis = {start: 0}
        low = {start: 0}
        parent = {start: None}
        count = 0
        cut = False

        def around(p):
            x, y = p
            return iter(((x + 1, y), (x - 1, y), (x, y - 1), (x, y + 1)))

        stack = [(start, around(start))]
        while stack:
            u, adj = stack[-1]
            v = next(adj, None)
            if v is None:
                stack.pop()
                p = parent[u]
                if p is not None:
                    low[p] = min(low[p], low[u])
                    if p != start and low[u] >= dis[p]:
                        cut = True
            elif v in land and v != parent[u]:
                if v in dis:
                    low[u] = min(low[u], dis[v])
                else:
                    if u == start:
                        count += 1
                    dis[v] = low[v] = len(dis)
                    parent[v] = u
                    stack.append((v, around(v)))
        if len(dis) != len(land):
            return 0
        return 1 if cut or count > 1 else 2
```

时间为 O(mn) 期望，辅助空间为 O(mn)。

## 边界与验证

先判断原图是否连通，原本多岛时即使某部分含割点也应返回零。只剩一格岛仍属连通。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
