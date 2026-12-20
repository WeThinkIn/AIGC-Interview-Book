# 3710. 最大划分因子

[力扣中国站原题](https://leetcode.cn/problems/maximum-partition-factor/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3701-3800.md)

将平面上的点分成两个非空组，让组内最近点对的曼哈顿距离尽量大。

## 按曼哈顿距离递增维护必须异组的关系

将所有点对按距离排序。使用两倍大小的并查集，点 i 与 i+n 分别表示它所在组和另一组。依次要求每对点分到两组，第一次发生冲突就返回当前距离。

## 为什么成立

距离小于 d 的所有点对都能满足异组时，组内距离至少为 d。若再要求当前距离为 d 的点对也异组会矛盾，就不可能取得大于 d 的答案。

## Python 3 实现

```python
class Solution:
    def maxPartitionFactor(self, points):
        n = len(points)
        if n == 2:
            return 0
        edges = []
        for i, (x, y) in enumerate(points):
            for j in range(i):
                a, b = points[j]
                edges.append((abs(x - a) + abs(y - b), i, j))
        edges.sort()
        parent = list(range(2 * n))
        size = [1] * (2 * n)

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            x, y = root(x), root(y)
            if x == y:
                return
            if size[x] < size[y]:
                x, y = y, x
            parent[y] = x
            size[x] += size[y]

        for d, u, v in edges:
            if root(u) == root(v):
                return d
            union(u, n + v)
            union(v, n + u)
```

时间为 O(n² log n)，辅助空间为 O(n²)。

## 边界与验证

两个点时各组只有一个点，按定义返回零。至少三个点时全部点对构成的完全图一定无法二分。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
