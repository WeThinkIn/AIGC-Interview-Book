# 2543. 判断一个点是否可以到达

[力扣中国站原题](https://leetcode.cn/problems/check-if-point-is-reachable/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

从坐标均为一的起点出发，可将单个坐标翻倍或减去另一个坐标，判断目标能否到达。

## 检查最大公约数是否为二的幂

求目标两坐标的最大公约数，检查二进制中是否只有一个置位。

## 为什么成立

相减保持公约数，翻倍只能增加因子二。反过来，目标有偶数时将其减半。两数都是奇数且不等时，把较大者先加上较小者再减半，严格缩小总和。逆推过程不引入公共奇因子，最后相等的奇数只能是一。

## Python 3 实现

```python
from math import gcd


class Solution:
    def isReachable(self, targetX, targetY):
        g = gcd(targetX, targetY)
        return g & (g - 1) == 0
```

时间为 O(log min(x,y))，辅助空间为 O(1)。

## 边界与验证

公约数为一也符合条件，对应二的零次幂。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 最大公约数 · 数论 · 欧几里得算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
