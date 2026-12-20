# 812. 最大三角形面积

[力扣中国站原题](https://leetcode.cn/problems/largest-triangle-area/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

从给定点集中选三个不同点，使三角形面积最大。

## 用叉积枚举三角形的两倍面积

枚举无序三点组，以第一个点为共同起点构造两个向量，取行列式绝对值，最后才除以二。

## 为什么成立

叉积绝对值等于两个向量张成的平行四边形面积，是所求面积的两倍。每个三点组合都只枚举一次，最大值不会遗漏。

## Python 3 实现

```python
from itertools import combinations


class Solution:
    def largestTriangleArea(self, points):
        best = 0
        for (x, y), (a, b), (u, v) in combinations(points, 3):
            area = abs((a - x) * (v - y) - (b - y) * (u - x))
            if area > best:
                best = area
        return best / 2
```

时间为 O(n³)，辅助空间为 O(n)，组合迭代器保存输入引用。

## 边界与验证

共线三点贡献零。所有中间比较使用整数，不受浮点误差影响。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学 · 多边形

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
