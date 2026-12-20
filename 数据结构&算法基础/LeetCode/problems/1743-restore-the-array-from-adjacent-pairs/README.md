# 1743. 从相邻元素对还原数组

[力扣中国站原题](https://leetcode.cn/problems/restore-the-array-from-adjacent-pairs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

已知互异元素数组中所有相邻的无序数对，恢复一个可行的原数组。

## 从度为一的端点沿路径向前

建立无向邻接表，选择只有一个邻居的点作为起点。之后在当前点的两个邻居里排除刚走来的点。

## 为什么成立

所有相邻关系构成一条简单路径。端点只有一个出口，内部节点除来路外也仅剩一个出口，顺次访问就能还原全部相邻关系。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def restoreArray(self, adjacentPairs):
        adj = defaultdict(list)
        for x, y in adjacentPairs:
            adj[x].append(y)
            adj[y].append(x)
        head = next(x for x, nb in adj.items() if len(nb) == 1)
        out = [head, adj[head][0]]
        while len(out) < len(adj):
            x, y = adj[out[-1]]
            out.append(y if x == out[-2] else x)
        return out
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

正序与反序都有效。长度为二时起点及其唯一邻居已构成答案。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
