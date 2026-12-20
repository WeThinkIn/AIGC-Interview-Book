# 478. 在圆内随机生成点

[力扣中国站原题](https://leetcode.cn/problems/generate-random-point-in-a-circle/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/generate-random-point-in-a-circle/submissions/764051581/)已核对 8/8 个用例。运行时间 16 ms，击败 **85.71%**，内存 29.3 MB，击败 25.27%。 [查看同语言对比](../../官方判题.md)

在给定圆盘中按面积均匀地随机选择一个点，返回它的直角坐标。

## 均匀抽取角度与半径的平方

独立生成两个单位区间随机数。第一个映射成整圆角度，第二个开平方后与半径相乘作为到圆心的距离，再做坐标平移。

## 为什么成立

半径为 r 的同心圆所占面积比例是 r²/R²。让距离的平方均匀分布，恰好使落在每个同心圆内的概率等于它的面积比例。角度独立均匀，所有方向对称。

## Python 3 实现

```python
from random import random
from math import cos, sin, tau, sqrt


class Solution:
    def __init__(self, radius, x_center, y_center):
        self.r = radius
        self.x = x_center
        self.y = y_center

    def randPoint(self):
        angle = random() * tau
        distance = self.r * sqrt(random())
        return [self.x + distance * cos(angle), self.y + distance * sin(angle)]
```

时间为 每次 O(1)，辅助空间为 O(1)。

## 边界与验证

直接让距离均匀分布会使点偏向圆心。圆心坐标要在极坐标转换完成后再加上。

本地通过 1 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

几何 · 数学 · 拒绝采样 · 随机化

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
