# 1011. 在 D 天内送达包裹的能力

[力扣中国站原题](https://leetcode.cn/problems/capacity-to-ship-packages-within-d-days/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

包裹必须按给定顺序运送，求在规定天数内完成运输所需的最小每日运力。

## 二分船的运力并按原顺序装满

运力下界为最重单件，上界为总重 S。对候选运力，每天尽量装下还没运走的最长前缀，统计所需天数。

## 为什么成立

固定运力时，每天装满能让已送达的包裹数不小于其他方案，因此使用的天数最少。运力越大，所需天数不会增加，可以二分第一个可行值。

## Python 3 实现

```python
class Solution:
    def shipWithinDays(self, weights, days):
        lo, hi = max(weights), sum(weights)
        while lo < hi:
            cap = (lo + hi) // 2
            used = 1
            load = 0
            for w in weights:
                if load + w > cap:
                    used += 1
                    if used > days:
                        break
                    load = 0
                load += w
            if used <= days:
                hi = cap
            else:
                lo = cap + 1
        return lo
```

时间为 O(n log(S+1))，辅助空间为 O(1)。

## 边界与验证

当天恰好装满仍可接受。规定天数等于包裹数量时，最大单件重量即可。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
