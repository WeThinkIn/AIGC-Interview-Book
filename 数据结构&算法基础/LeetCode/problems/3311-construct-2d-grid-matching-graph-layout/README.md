# 3311. 构造符合图结构的二维矩阵

[力扣中国站原题](https://leetcode.cn/problems/construct-2d-grid-matching-graph-layout/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3301-3400.md)

给出可由矩形网格形成的无向图，恢复一个节点排列，使上下左右相邻关系与边集完全一致。

## 由到相邻两个角点的距离解出坐标

若存在度数为一的点，图就是一条链。否则任选一个度为二的角点，用广度优先搜索找到离它最近的另一个角点，将这两点作为首行两端。再次搜索得到每个点到两端的距离。

## 为什么成立

宽度为 w 的网格中，坐标为 (r,c) 的点到首行两端的距离分别是 r+c 和 r+w−1−c。二者相加就能确定行号，再求列号。最近的角点一定与起点同边。

## Python 3 实现

```python
class Solution:
    def constructGridLayout(self, n, edges):
        graph = [[] for _ in range(n)]
        for a, b in edges:
            graph[a].append(b)
            graph[b].append(a)

        def distances(src):
            dist = [-1] * n
            dist[src] = 0
            queue = [src]
            for u in queue:
                for v in graph[u]:
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1
                        queue.append(v)
            return dist

        start = min(range(n), key=lambda i: len(graph[i]))
        d = distances(start)
        if len(graph[start]) == 1:
            row = [None] * n
            for i, t in enumerate(d):
                row[t] = i
            return [row]
        other = min(
            (i for i in range(n) if i != start and len(graph[i]) == 2),
            key=d.__getitem__,
        )
        w = d[other] + 1
        e = distances(other)
        out = [[-1] * w for _ in range(n // w)]
        for i in range(n):
            x = (d[i] + e[i] - w + 1) // 2
            out[x][d[i] - x] = i
        return out
```

时间为 O(n+E)，辅助空间为 O(n+E)。

## 边界与验证

网格可旋转或翻转。两排网格也有四个度为二的角点，不能以是否出现度四节点判断是不是一维。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 数组 · 哈希表 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
