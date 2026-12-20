# 1970. 你能穿过矩阵的最后一天

[力扣中国站原题](https://leetcode.cn/problems/last-day-where-you-can-still-cross/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每天有一个格子被淹没，求最后还能从首行沿陆地走到末行的天数。

## 逆序恢复陆地并用并查集连接上下边界

从全部被淹的终态开始，倒序恢复格子，连接相邻陆地。用两个额外节点分别代表上边界与下边界，每恢复一格就检查两边界是否连通。

## 为什么成立

逆向只增加陆地，连通块可用并查集维护。恢复下标 d 的格子后，地图正对应已经过 d 天，逆序第一次出现连通就是正序最后可通过的日期。

## Python 3 实现

```python
class Solution:
    def latestDayToCross(self, row, col, cells):
        n = row * col
        parent = list(range(n + 2))
        size = [1] * (n + 2)
        land = bytearray(n)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i, j):
            a, b = find(i), find(j)
            if a != b:
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]

        for d in range(n - 1, -1, -1):
            x, y = cells[d]
            u = (x - 1) * col + y - 1
            land[u] = 1
            if x == 1:
                union(u, n)
            if x == row:
                union(u, n + 1)
            if y > 1 and land[u - 1]:
                union(u, u - 1)
            if y < col and land[u + 1]:
                union(u, u + 1)
            if x > 1 and land[u - col]:
                union(u, u - col)
            if x < row and land[u + col]:
                union(u, u + col)
            if find(n) == find(n + 1):
                return d
```

时间为 O(Nα(N))，N 为总格数，辅助空间为 O(N)。

## 边界与验证

题目格子坐标从一开始，内部一维编号从零开始。判断左右邻居时要防止跨行。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
