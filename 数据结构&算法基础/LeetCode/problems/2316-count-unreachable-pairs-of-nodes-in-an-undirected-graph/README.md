# 2316. 统计无向图中无法互相到达点对数

[力扣中国站原题](https://leetcode.cn/problems/count-unreachable-pairs-of-nodes-in-an-undirected-graph/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

给定无向图，统计没有任何路径互相到达的无序顶点对。

## 并查集合并时扣除新连通的点对

开始假设每个顶点独立，答案为全部点对数。遍历边，每当两个不同分量合并时，就减掉它们大小的乘积。

## 为什么成立

大小为 a 和 b 的两个分量接通后，恰有 ab 对原本分属两边的顶点第一次连通。已在同一分量中的边不影响计数，因而每个可达点对只被减去一次。

## Python 3 实现

```python
class Solution:
    def countPairs(self, n, edges):
        parent = list(range(n))
        size = [1] * n

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        pairs = n * (n - 1) // 2
        for a, b in edges:
            a, b = find(a), find(b)
            if a == b:
                continue
            if size[a] < size[b]:
                a, b = b, a
            pairs -= size[a] * size[b]
            parent[b] = a
            size[a] += size[b]
        return pairs
```

时间为 O(n + m α(n))，辅助空间为 O(n)。

## 边界与验证

孤立点作为大小为一的独立分量保留。没有边时返回全部无序点对数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
