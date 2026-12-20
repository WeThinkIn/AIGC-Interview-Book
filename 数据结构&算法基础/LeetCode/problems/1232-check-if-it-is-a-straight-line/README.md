# 1232. 缀点成线

[力扣中国站原题](https://leetcode.cn/problems/check-if-it-is-a-straight-line/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

判断若干互异的二维坐标是否在同一直线上。

## 以首两点确定方向并逐个检查叉积

用前两个点确定非零方向向量，从首点到其余各点的位移都必须与这个向量平行。

## 为什么成立

二维向量叉积为零等价于平行或某一向量为零。因为基准向量非零，所有通过检验的点都落在同一条直线上。

## Python 3 实现

```python
class Solution:
    def checkStraightLine(self, coordinates):
        x, y = coordinates[0]
        a, b = coordinates[1]
        dx, dy = a - x, b - y
        return all((u - x) * dy == (v - y) * dx for u, v in coordinates)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

使用整数乘法，无需处理竖直线的无穷斜率或浮点误差。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
