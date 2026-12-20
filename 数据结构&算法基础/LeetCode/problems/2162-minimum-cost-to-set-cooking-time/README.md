# 2162. 设置时间的最少代价

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-set-cooking-time/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

微波炉将输入右对齐为两位分钟和两位秒数，按键和移动手指都有费用，求设置目标秒数的最低代价。

## 枚举标准时间与借一分钟两种按法

把总秒数除以六十，先看商和余数，再尝试分钟减一、秒数加六十。保留每段都不超过九十九的表示，省略前导零后逐位计费。

## 为什么成立

秒数能在零到九十九之间，表示同一时间的两个秒数必须相差六十的倍数，故最多两种。多按前导零会增加按键费且不会减少到首个有效数字的移动次数。

## Python 3 实现

```python
class Solution:
    def minCostSetTime(self, startAt, moveCost, pushCost, targetSeconds):
        m, s = divmod(targetSeconds, 60)
        best = float("inf")
        for minutes, seconds in ((m, s), (m - 1, s + 60)):
            if 0 <= minutes <= 99 and seconds <= 99:
                prev = str(startAt)
                cost = 0
                for ch in str(100 * minutes + seconds):
                    cost += pushCost + moveCost * (ch != prev)
                    prev = ch
                best = min(best, cost)
        return best
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

目标达六千秒时标准分钟可能是三位，要检查借位后的表示。中间和末尾的零必须保留。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
