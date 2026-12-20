# 808. 分汤

[力扣中国站原题](https://leetcode.cn/problems/soup-servings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

求第一种汤先分完的概率加上两种同时分完概率的一半。

## 缩放容量后按四种等概率操作递推

以二十五毫升为一份，分别向上取整。按两种汤的剩余份数缓存结果。对于至少六百份的大容量，可在误差范围内直接返回一。

## 为什么成立

每次总共取四份，第二种取零到三份且均匀分布。若第二种不晚于第一种分完，则前 t=⌈u/2⌉ 次预先抽取的第二种份数之和至少为 u。其均值为 1.5t，由 Hoeffding 不等式，此事件概率至多为 exp(−2(u−1.5t)²/(9t))。u 至少六百时上界小于 10⁻⁵。其余容量按全概率公式精确递推。

## Python 3 实现

```python
from functools import cache


class Solution:
    def soupServings(self, n):
        units = (n + 24) // 25
        if units >= 600:
            return 1.0

        @cache
        def chance(a, b):
            if a <= 0:
                return 0.5 if b <= 0 else 1.0
            if b <= 0:
                return 0.0
            return (
                chance(a - 4, b)
                + chance(a - 3, b - 1)
                + chance(a - 2, b - 2)
                + chance(a - 1, b - 3)
            ) / 4

        return chance(units, units)
```

时间为 O(min(u,600)²)，u 为向上取整的 25 毫升份数，辅助空间为 O(min(u,600)²)。

## 边界与验证

初始为零也算同时分完，返回一半。两份汤在最后一次可以不足各自的预定取量。

本地通过 2 组公开输入和 95 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 概率与统计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
