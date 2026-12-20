# LCP 29. 乐团站位

[力扣中国站原题](https://leetcode.cn/problems/SNJvJP/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

方阵由左上角开始顺时针向内循环填入一到九，求给定坐标的数值。

## 直接计算螺旋圈层偏移

到四边的最短距离决定所在圈。用整个方阵面积减去当前圈及内部的正方形面积，得到之前的格数，再按上、右、下、左计算圈内步数。

## 为什么成立

之前每个外圈都完整填满，当前圈恰从其左上角重新开始。走过整边的步数加上本边偏移，给出唯一的全局次序。

## Python 3 实现

```python
class Solution:
    def orchestraLayout(self, num, xPos, yPos):
        r, c = xPos, yPos
        a = min(r, c, num - 1 - r, num - 1 - c)
        b = num - 1 - a
        w = b - a
        before = num * num - (w + 1) ** 2
        if r == a:
            offset = c - a
        elif c == b:
            offset = w + r - a
        elif r == b:
            offset = 2 * w + b - c
        else:
            offset = 3 * w + b - r
        return (before + offset) % 9 + 1
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

使用零基步数，最后模九再加一。奇数阶方阵中心的一格也能按上边分支处理。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
