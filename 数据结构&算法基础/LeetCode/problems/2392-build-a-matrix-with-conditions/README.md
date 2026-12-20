# 2392. 给定条件下构造矩阵

[力扣中国站原题](https://leetcode.cn/problems/build-a-matrix-with-conditions/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

在 k 行 k 列的矩阵中放置一到 k 各一次，满足指定的上下和左右关系，其他位置填零。

## 把行列约束拆成两次拓扑排序

上下关系只限制行号，左右关系只限制列号，各自建图做拓扑排序。一个数字在两个序列中的位置分别作为它的行号与列号。

## 为什么成立

任一方向存在环就会要求某个坐标严格小于自身。两个排序都成功时，每个数字拥有互不相同的行号，坐标不会冲突，所有严格顺序也满足。

## Python 3 实现

```python
from collections import deque


class Solution:
    def buildMatrix(self, k, rowConditions, colConditions):
        def order(pairs):
            nxt = [[] for _ in range(k + 1)]
            degree = [0] * (k + 1)
            for a, b in pairs:
                nxt[a].append(b)
                degree[b] += 1
            queue = deque(i for i in range(1, k + 1) if not degree[i])
            result = []
            while queue:
                u = queue.popleft()
                result.append(u)
                for v in nxt[u]:
                    degree[v] -= 1
                    if degree[v] == 0:
                        queue.append(v)
            return result

        rows = order(rowConditions)
        cols = order(colConditions)
        if len(rows) < k or len(cols) < k:
            return []
        pos = {x: i for i, x in enumerate(cols)}
        out = [[0] * k for _ in range(k)]
        for i, v in enumerate(rows):
            out[i][pos[v]] = v
        return out
```

时间为 O(k²+E)，辅助空间为 O(k+E) 不计结果。

## 边界与验证

相同约束可能重复出现，记录入度和释放入度的次数必须保持一致。E 为约束条数。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 拓扑排序 · 数组 · 有向无环图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
