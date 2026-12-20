# 1401. 圆和矩形是否有重叠

[力扣中国站原题](https://leetcode.cn/problems/circle-and-rectangle-overlapping/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

判断闭圆盘与边平行于坐标轴的矩形是否有公共点。

## 求圆心到矩形的最短距离

分别计算圆心横纵坐标到对应区间的最小偏移。将两个偏移量的平方和与半径平方比较。

## 为什么成立

欧氏距离的平方是两个独立方向的平方和，矩形允许分别选取两坐标的最近值。最近点落在圆盘内或边界上时两者必定相交。

## Python 3 实现

```python
class Solution:
    def checkOverlap(self, radius, xCenter, yCenter, x1, y1, x2, y2):
        dx = max(x1 - xCenter, 0, xCenter - x2)
        dy = max(y1 - yCenter, 0, yCenter - y2)
        return dx * dx + dy * dy <= radius * radius
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

圆心位于矩形内时两项偏移都是零。刚好相切也算重叠。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
