# 310. 最小高度树

[力扣中国站原题](https://leetcode.cn/problems/minimum-height-trees/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/minimum-height-trees/submissions/764044177/)已核对 71/71 个用例。运行时间 34 ms，击败 **96.09%**，内存 27 MB，击败 94.46%。 [查看同语言对比](../../官方判题.md)

在无向树中找出所有能使树高最小的根。

## 同步剥去最外层叶子

从度为一的节点开始，成批移除叶子，更新相邻点的度数，把新产生的叶子留给下一轮。最后只剩一个或两个节点。

## 为什么成立

当节点数大于二时，叶子的最远距离比相邻内部点更长。同步删掉所有叶子后，每个内部点的最远距离都恰好减少一，最小者不变。

## Python 3 实现

```python
class Solution:
    def findMinHeightTrees(self, n, edges):
        if n <= 2:
            return list(range(n))
        adj = [[] for _ in range(n)]
        degree = [0] * n
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
            degree[a] += 1
            degree[b] += 1
        leaves = [i for i, d in enumerate(degree) if d == 1]
        while n > 2:
            n -= len(leaves)
            nxt = []
            for leaf in leaves:
                for v in adj[leaf]:
                    degree[v] -= 1
                    if degree[v] == 1:
                        nxt.append(v)
            leaves = nxt
        return leaves
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

每轮必须整体删除当前叶子。只有一个节点的树度数为零，需要单独返回。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
