# 883. 三维形体投影面积

[力扣中国站原题](https://leetcode.cn/problems/projection-area-of-3d-shapes/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

计算由单位立方体构成的网格形体在三个坐标平面上的投影面积之和。

## 分别计算非空底面格数与两侧最高轮廓

从上往下看，所有正高度格子各占一格。两个侧面分别按每行、每列的最大高度累加。

## 为什么成立

每个位置的立方体从底面连续堆放，投影到同一竖列后互相覆盖，留下的高度恰好为最高的一摞。

## Python 3 实现

```python
class Solution:
    def projectionArea(self, grid):
        return (
            sum(x > 0 for row in grid for x in row)
            + sum(map(max, grid))
            + sum(map(max, zip(*grid)))
        )
```

时间为 O(n²)，辅助空间为 O(n)，转置迭代器。

## 边界与验证

零高度格子没有底面投影。三个方向的投影按题意分别累加。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
