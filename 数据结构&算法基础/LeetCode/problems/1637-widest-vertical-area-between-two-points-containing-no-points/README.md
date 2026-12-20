# 1637. 两点之间不包含任何点的最宽垂直区域

[力扣中国站原题](https://leetcode.cn/problems/widest-vertical-area-between-two-points-containing-no-points/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

在给定点集之间寻找内部没有点的最宽竖直区域。

## 排序横坐标并找相邻最大间隔

只提取各点横坐标并排序，返回相邻差的最大值。

## 为什么成立

两条竖线之间是否有点只由横坐标决定。内部无点的有效间隙可以一直延伸到相邻的两个横坐标位置，因此最大间隔一定在相邻项之间。

## Python 3 实现

```python
class Solution:
    def maxWidthOfVerticalArea(self, points):
        xs = sorted(x for x, y in points)
        return max(xs[i] - xs[i - 1] for i in range(1, len(xs)))
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

相同横坐标对应零宽间隙，所有点纵向排列时答案为零。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
