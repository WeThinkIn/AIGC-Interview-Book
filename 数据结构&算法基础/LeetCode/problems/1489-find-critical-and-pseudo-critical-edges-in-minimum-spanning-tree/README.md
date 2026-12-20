# 1489. 找到最小生成树里的关键边和伪关键边

[力扣中国站原题](https://leetcode.cn/problems/find-critical-and-pseudo-critical-edges-in-minimum-spanning-tree/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

区分出现在每棵最小生成树中的关键边和仅出现在部分最小生成树中的伪关键边。

## 按权值缩点后用桥区分两类生成树边

依次处理同权边组。先把更轻边连通的顶点视为同一节点，丢弃组内自环，在剩余多重图上用深度优先搜索找桥。完成分类后统一合并本组。

## 为什么成立

更轻路径已连通的端点不应再用较重边连接。缩点图的桥必须由本组选择，否则只能付更高代价连接。非桥可以通过同权环交换，存在选它和不选它的两种最小生成树。

## Python 3 实现

```python
from collections import defaultdict
from itertools import groupby


class Solution:
    def findCriticalAndPseudoCriticalEdges(self, n, edges):
        parent = [-1] * n

        def root(i):
            while parent[i] >= 0:
                if parent[parent[i]] >= 0:
                    parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def join(x, y):
            a, b = root(x), root(y)
            if a == b:
                return
            if parent[a] > parent[b]:
                a, b = b, a
            parent[a] += parent[b]
            parent[b] = a

        must = []
        optional = []
        ordered = sorted((w, a, b, i) for i, (a, b, w) in enumerate(edges))
        for _, bucket in groupby(ordered, key=lambda row: row[0]):
            graph = defaultdict(list)
            pending = []
            for w, a, b, i in bucket:
                u, v = root(a), root(b)
                if u == v:
                    continue
                graph[u].append((v, i))
                graph[v].append((u, i))
                pending.append((u, v, i))
            time = {}
            low = {}
            bridges = set()

            def visit(u, edge):
                time[u] = low[u] = len(time)
                for v, e in graph[u]:
                    if e == edge:
                        continue
                    if v in time:
                        low[u] = min(low[u], time[v])
                    else:
                        visit(v, e)
                        low[u] = min(low[u], low[v])
                        if low[v] > time[u]:
                            bridges.add(e)

            for u in graph:
                if u not in time:
                    visit(u, -1)
            for a, b, i in pending:
                (must if i in bridges else optional).append(i)
                join(a, b)
        return [must, optional]
```

时间为 O(E log E+V)，辅助空间为 O(V+E)。

## 边界与验证

缩点后可能出现平行边，搜索时只跳过来时那条边的原始编号。每组可能含多个分量。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 图 · Kruskal 算法 · 最小生成树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
