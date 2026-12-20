# 2368. 受限条件下可到达节点的数目

[力扣中国站原题](https://leetcode.cn/problems/reachable-nodes-with-restrictions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

树中给出若干不能经过的节点，求从零号节点能够到达的节点数量。

## 移除受限节点后遍历零号节点的连通分量

标记受限点，仅对两端都允许访问的边建邻接表。由零号节点出发，发现新邻居就标记并加入待处理列表。

## 为什么成立

避开受限节点的路径恰好是删去这些点及相连边后仍存在的路径。遍历会发现零号点所在分量的每个节点一次，列表长度就是可达数。

## Python 3 实现

```python
class Solution:
    def reachableNodes(self, n, edges, restricted):
        blocked = bytearray(n)
        for x in restricted:
            blocked[x] = 1
        adj = [[] for _ in range(n)]
        for a, b in edges:
            if not blocked[a] and not blocked[b]:
                adj[a].append(b)
                adj[b].append(a)
        q = [0]
        blocked[0] = 1
        for u in q:
            for v in adj[u]:
                if not blocked[v]:
                    blocked[v] = 1
                    q.append(v)
        return len(q)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

零号节点本身也要计数。即使它的全部邻居都被限制，答案仍为一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 并查集

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
