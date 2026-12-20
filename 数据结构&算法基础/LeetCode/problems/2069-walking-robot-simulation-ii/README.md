# 2069. 模拟行走机器人 II

[力扣中国站原题](https://leetcode.cn/problems/walking-robot-simulation-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

机器人从左下角向东走，越界前逆时针转向，反复移动后查询坐标和朝向。

## 按周长取余区分初始原点与走完一圈的原点

只存总步数在一圈内的位置。初始用零，开始走动后余数范围取一到周长，按落点所在的四条边推算坐标与方向。

## 为什么成立

每走完一圈，机器人都回到原点并朝南，此后移动规律重复。每条边内部朝向固定，在角上仍保留刚走完那条边的方向，所以按四段闭合终点划分即可。

## Python 3 实现

```python
class Robot:
    def __init__(self, width, height):
        self.w = width - 1
        self.h = height - 1
        self.perimeter = 2 * (self.w + self.h)
        self.d = 0

    def step(self, num):
        self.d = (self.d + num - 1) % self.perimeter + 1

    def _state(self):
        d, w, h = self.d, self.w, self.h
        if d <= w:
            return d, 0, "East"
        if d <= w + h:
            return w, d - w, "North"
        if d <= 2 * w + h:
            return 2 * w + h - d, h, "West"
        return 0, self.perimeter - d, "South"

    def getPos(self):
        x, y, _ = self._state()
        return [x, y]

    def getDir(self):
        return self._state()[2]
```

时间为 每次操作 O(1)，辅助空间为 O(1)。

## 边界与验证

初始方向朝东，走过完整一圈后朝南。只有下一步要越界时才会转弯。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
