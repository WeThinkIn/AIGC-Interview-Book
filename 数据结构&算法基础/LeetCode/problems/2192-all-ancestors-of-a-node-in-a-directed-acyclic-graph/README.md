# 2192. 有向无环图中一个节点的所有祖先

[力扣中国站原题](https://leetcode.cn/problems/all-ancestors-of-a-node-in-a-directed-acyclic-graph/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

求有向无环图中每个点的所有祖先，按编号递增返回。

## 按拓扑顺序传播祖先位集

从零入度顶点开始拓扑遍历，把节点自己的编号和所有已知祖先合在一起传给每个后继。最后从低位到高位读取每个位集。

## 为什么成立

一条到达节点的路径必经某个直接前驱。等到所有前驱都处理完，收到的并集恰好是完整祖先集合，位运算自动去重。

## Python 3 实现

```python
class Solution:
    def getAncestors(self, n, edges):
        adj = [[] for _ in range(n)]
        deg = [0] * n
        for u, v in edges:
            adj[u].append(v)
            deg[v] += 1
        q = [i for i, d in enumerate(deg) if not d]
        masks = [0] * n
        for u in q:
            incoming = masks[u] | (1 << u)
            for v in adj[u]:
                masks[v] |= incoming
                deg[v] -= 1
                if not deg[v]:
                    q.append(v)
        return [[i for i, b in enumerate(bin(x)[2:][::-1]) if b == "1"] for x in masks]
```

时间为 O(n² + m⌈n/w⌉)，m 为边数，w 为机器字长，辅助空间为 O(n + m + n⌈n/w⌉)，不计返回值。

## 边界与验证

源点没有祖先，自己的位只在传给后继时加入。图可能有多个连通分量。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
