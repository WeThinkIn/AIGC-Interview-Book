# 1515. 服务中心的最佳位置

[力扣中国站原题](https://leetcode.cn/problems/best-position-for-a-service-centre/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

选择平面上一点使到所有客户的欧氏距离之和最小，返回该距离和。

## 在客户包围盒内做嵌套黄金分割搜索

将范围限制在横纵坐标的最小和最大值之间。给定横坐标先优化纵坐标，再对每列的最小距离和搜索。黄金分割每轮复用一个评价值。

## 为什么成立

投影回包围盒不会让任何客户更远。距离和是联合凸函数，固定一个坐标后仍然凸，对另一坐标先取最小所得的函数也凸。两层搜索均可安全缩小最优点所在区间。

## Python 3 实现

```python
from math import hypot, sqrt


class Solution:
    def getMinDistSum(self, positions):
        xs, ys = zip(*positions)
        a, b = min(xs), max(xs)
        c, d = min(ys), max(ys)
        ratio = (sqrt(5) - 1) / 2

        def minimize(fun, l, r):
            if l == r:
                return fun(l)
            x = r - ratio * (r - l)
            y = l + ratio * (r - l)
            fx, fy = fun(x), fun(y)
            while r - l > 1e-9:
                if fx < fy:
                    r, y, fy = y, x, fx
                    x = r - ratio * (r - l)
                    fx = fun(x)
                else:
                    l, x, fx = x, y, fy
                    y = l + ratio * (r - l)
                    fy = fun(y)
            return min(fx, fy)

        def column(x):
            return minimize(
                lambda y: sum(hypot(u - x, v - y) for u, v in positions), c, d
            )

        return minimize(column, a, b)
```

时间为 O(n log²(D/ε+2))，D 为坐标跨度，ε 为坐标精度，辅助空间为 O(n)。

## 边界与验证

横坐标或纵坐标完全相同时直接在固定值求解。目标在客户位置不可导，区间搜索无需除以距离。

本地通过 2 组公开输入和 28 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学 · 随机化

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
