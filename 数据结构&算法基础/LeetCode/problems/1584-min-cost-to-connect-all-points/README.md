# 1584. 连接所有点的最小费用

[力扣中国站原题](https://leetcode.cn/problems/min-cost-to-connect-all-points/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

用曼哈顿距离作为连线费用，使所有点连通并令总费用最小。

## 稠密图 Prim 算法按需计算曼哈顿距离

从任一点出发，维护每个未选点到已选集合的最小连边成本。每轮取最小项加入树，并只用新点更新其余记录。

## 为什么成立

每轮选中的边是跨越已选点和未选点之间割的最轻边。根据最小生成树的割性质，总存在一棵最优树包含当前选择。

## Python 3 实现

```python
class Solution:
    def minCostConnectPoints(self, points):
        n = len(points)
        best = [float("inf")] * n
        best[0] = 0
        used = bytearray(n)
        total = 0
        for _ in range(n):
            v = min((j for j in range(n) if not used[j]), key=best.__getitem__)
            used[v] = 1
            total += best[v]
            x, y = points[v]
            for j, (a, b) in enumerate(points):
                if not used[j]:
                    d = abs(a - x) + abs(b - y)
                    if d < best[j]:
                        best[j] = d
        return total
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

不创建完整距离矩阵。只有一个点时初始边权为零，无需实际连线。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 图 · 数组 · Kruskal 算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
