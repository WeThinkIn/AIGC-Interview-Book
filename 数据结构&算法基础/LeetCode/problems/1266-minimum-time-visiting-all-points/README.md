# 1266. 访问所有点的最小时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-visiting-all-points/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

每秒可以横向、纵向或斜向走一格，求按给定顺序访问所有点的最短时间。

## 对每段取横纵坐标差的较大值

逐段计算两个坐标的绝对差，累加两者中的较大值。

## 为什么成立

每秒在任一坐标上最多前进一格，较大差值给出时间下界。先同时移动两个方向，再补余下单轴距离，正好取到该下界。

## Python 3 实现

```python
class Solution:
    def minTimeToVisitAllPoints(self, points):
        total = 0
        for i in range(1, len(points)):
            x, y = points[i - 1]
            u, v = points[i]
            total += max(abs(x - u), abs(y - v))
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相邻点相同需要零秒。未来要访问的点可以经过，但不能因此跳过既定顺序。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
