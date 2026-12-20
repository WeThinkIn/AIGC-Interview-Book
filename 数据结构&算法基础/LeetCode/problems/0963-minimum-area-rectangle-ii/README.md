# 963. 最小面积矩形 II

[力扣中国站原题](https://leetcode.cn/problems/minimum-area-rectangle-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

从点集中选四个点组成任意方向的矩形，求最小正面积。

## 按对角线中点与长度分组

枚举点对，以两倍中点坐标和长度平方为键分组。组内任意两条对角线构成矩形，用相邻两边的叉积绝对值求面积。

## 为什么成立

对角线等长且互相平分是非退化矩形的充要条件。每条对角线只需保留一个端点，它与另一条对角线的两端正好构成一对邻边。

## Python 3 实现

```python
from itertools import combinations
from collections import defaultdict


class Solution:
    def minAreaFreeRect(self, points):
        groups = defaultdict(list)
        best = float("inf")
        for (x, y), (u, v) in combinations(points, 2):
            key = (x + u, y + v, (x - u) ** 2 + (y - v) ** 2)
            for a, b in groups[key]:
                area = abs((x - a) * (v - b) - (y - b) * (u - a))
                if 0 < area < best:
                    best = area
            groups[key].append((x, y))
        return 0 if best == float("inf") else best
```

时间为 O(n³)，辅助空间为 O(n²)。

## 边界与验证

每组点对互不共享端点，至多有 n/2 对。用整数计算中点和长度的标识，避免浮点误差。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
