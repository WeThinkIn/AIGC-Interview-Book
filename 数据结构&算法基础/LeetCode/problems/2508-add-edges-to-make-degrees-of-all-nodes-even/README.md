# 2508. 添加边使所有节点度数都为偶数

[力扣中国站原题](https://leetcode.cn/problems/add-edges-to-make-degrees-of-all-nodes-even/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

无向简单图最多添加两条新边，不能重边或自环，判断能否让所有点的度都为偶数。

## 按奇度点数量列举两条边能修正的情况

先记录邻居集合和奇度点列表。两个奇点可以直接连边，若已有边则寻找与两点都不邻接的中间点。四个奇点时检查三种两两配对。

## 为什么成立

每条新增边恰好翻转两个端点的奇偶性。两个奇点需要直接连接，或各接同一个偶点以抵消该点变化。四个奇点只能各使用一次，超过四个奇点则无法完成。

## Python 3 实现

```python
class Solution:
    def isPossible(self, n, edges):
        adj = [set() for _ in range(n + 1)]
        for x, y in edges:
            adj[x].add(y)
            adj[y].add(x)
        odd = [i for i in range(1, n + 1) if len(adj[i]) % 2]
        if not odd:
            return True
        if len(odd) == 2:
            a, b = odd
            if b not in adj[a]:
                return True
            return any(i not in adj[a] and i not in adj[b] for i in range(1, n + 1))
        if len(odd) == 4:
            a, b, c, d = odd
            return any(
                x not in adj[a] and z not in adj[y]
                for x, y, z in ((b, c, d), (c, b, d), (d, b, c))
            )
        return False
```

时间为 O(n + m)，辅助空间为 O(n + m)。

## 边界与验证

零个奇点可以不加边。两个奇点已相邻时，它们各自已在对方的邻接表里，枚举中间点自然排除了两端。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
