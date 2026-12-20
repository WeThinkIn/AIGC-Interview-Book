# 2492. 两个城市间路径的最小分数

[力扣中国站原题](https://leetcode.cn/problems/minimum-score-of-a-path-between-two-cities/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

道路双向可重复经过，路径分数取其中最小道路长度，求一号城市到最后一号城市的最低路径分数。

## 求一号城市所在连通分量的最小边权

从一号城市遍历整个连通分量，把所有经过的邻接边的长度与全局最小值比较，记录最小的一条。

## 为什么成立

任意合法路径只能使用该分量中的边。反过来，先走到最小边的一端，经过它，再走到目的地一定可行，因为道路允许重复经过。故分量最小边给出的下界能达到。

## Python 3 实现

```python
class Solution:
    def minScore(self, n, roads):
        adj = [[] for _ in range(n + 1)]
        for a, b, w in roads:
            adj[a].append((b, w))
            adj[b].append((a, w))
        seen = bytearray(n + 1)
        seen[1] = 1
        q = [1]
        best = float("inf")
        for x in q:
            for y, d in adj[x]:
                if d < best:
                    best = d
                if not seen[y]:
                    seen[y] = 1
                    q.append(y)
        return best
```

时间为 O(n + m)，辅助空间为 O(n + m)。

## 边界与验证

到达终点后不能立即停止，旁支可能有更小的边。即使邻居已经访问过，也要检查边权。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
