# 1761. 一个图中连通三元组的最小度数

[力扣中国站原题](https://leetcode.cn/problems/minimum-degree-of-a-connected-trio-in-a-graph/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

求无向简单图中三点两两相连且对外连边最少的三元组度数。

## 用度数排序后的位集找最轻的公共邻居

按节点度数升序分配位编号，每个点用位集保存邻居。枚举一条边时，将两端邻居取交集，取最低有效位对应的点组成三角形。

## 为什么成立

固定一条边后，第三个点越低度越优，最低位正好对应最低度的公共邻居。三角形的三条内部边在度数和中各出现两次，扣去六就是外连数。

## Python 3 实现

```python
class Solution:
    def minTrioDegree(self, n, edges):
        deg = [0] * (n + 1)
        for x, y in edges:
            deg[x] += 1
            deg[y] += 1
        order = sorted(range(1, n + 1), key=deg.__getitem__)
        bit = [0] * (n + 1)
        for i, u in enumerate(order):
            bit[u] = 1 << i
        adj = [0] * (n + 1)
        for u, v in edges:
            adj[u] |= bit[v]
            adj[v] |= bit[u]
        best = 3 * n
        for u, v in edges:
            common = adj[u] & adj[v]
            if common:
                w = order[(common & -common).bit_length() - 1]
                best = min(best, deg[u] + deg[v] + deg[w] - 6)
                if not best:
                    return 0
        return best if best < 3 * n else -1
```

时间为 O(n log n+m⌈n/w⌉)，w 为机器字长，辅助空间为 O(n⌈n/w⌉) 个机器字。

## 边界与验证

没有任何公共邻居时返回负一。外连数为零时已经达到下界，可以提前结束。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
