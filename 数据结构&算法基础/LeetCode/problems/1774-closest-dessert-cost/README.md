# 1774. 最接近目标价格的甜点成本

[力扣中国站原题](https://leetcode.cn/problems/closest-dessert-cost/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

选择一种基料，每种配料可取零到两份，求最接近目标的总价，等距取较低价格。

## 用可达价格位集同时处理零份、一份和两份配料

把所有基料价格标记到位集中。每种配料更新时并入原可达集合分别左移一份价和两份价的结果。最后找目标上下最近的置位。

## 为什么成立

初始每个置位都对应恰好一种基料。每次只从更新前的位集产生三种选择，因此不会多取当前配料。全部处理后，目标两侧最近的可达值包含最优解。

## Python 3 实现

```python
class Solution:
    def closestCost(self, baseCosts, toppingCosts, target):
        bits = 0
        for b in baseCosts:
            bits |= 1 << b
        for t in toppingCosts:
            bits |= (bits << t) | (bits << (2 * t))
        if (bits >> target) & 1:
            return target
        lower = (bits & ((1 << target) - 1)).bit_length() - 1
        above = bits >> target
        if not above:
            return lower
        upper = target + (above & -above).bit_length() - 1
        return lower if lower >= 0 and target - lower <= upper - target else upper
```

时间为 O((n+m)⌈S/w⌉)，S 为总价上界，w 为机器字长，辅助空间为 O(⌈S/w⌉) 个机器字。

## 边界与验证

若所有基料都比目标贵，目标以下没有候选。命中目标时可直接返回。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 回溯 · 背包问题

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
