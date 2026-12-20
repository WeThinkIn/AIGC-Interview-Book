# 1632. 矩阵转换后的排名

[力扣中国站原题](https://leetcode.cn/problems/rank-transform-of-a-matrix/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

在同行或同列内保持值的大小关系和相等关系，给矩阵各位置分配尽量小的正整数排名。

## 同值批次内合并行列，再统一推进排名

按数值递增处理。对同一值，把每个位置对应的行节点和列节点做并查集合并，求每个连通组涉及的所有行列已有排名的最大值加一。整批确定后统一更新。

## 为什么成立

通过同行同列关系相连的等值位置必须同级。每组至少要超过所有相邻更小值的排名，取恰好多一既满足约束也最小。不同组没有共同的行列，不会互相抬高。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def matrixRankTransform(self, matrix):
        m, n = len(matrix), len(matrix[0])
        groups = defaultdict(list)
        for i, row in enumerate(matrix):
            for j, x in enumerate(row):
                groups[x].append((i, m + j))
        rank = [0] * (n + m)
        out = [[0] * n for _ in range(m)]
        for x in sorted(groups):
            entries = groups[x]
            if len(entries) == 1:
                i, j = entries[0]
                rank[i] = rank[j] = out[i][j - m] = 1 + max(rank[i], rank[j])
                continue
            parent = {}

            def root(i):
                parent.setdefault(i, i)
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            for i, j in entries:
                parent[root(i)] = root(j)
            levels = {}
            for i, j in entries:
                k = root(i)
                levels[k] = max(levels.get(k, 0), rank[i] + 1, rank[j] + 1)
            for i, j in entries:
                rank[i] = rank[j] = out[i][j - m] = levels[root(i)]
        return out
```

时间为 O(mn log(mn+1)) 期望，辅助空间为 O(mn)。

## 边界与验证

只在同一数值批次内保持并查集。没有行列关联的两个等值位置可以有不同排名。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 图 · 拓扑排序 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
