# 2448. 使数组相等的最小开销

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-make-array-equal/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每个数组元素增加或减少一的成本各不相同，求把所有值调成相同整数的最低总费用。

## 用加权中位数最小化绝对距离和

按数值对元素和单位费用排序，累计权重直到达到总权重的一半，用当前位置的数值作为目标，累加每项到目标的带权距离。

## 为什么成立

目标向右移动一个单位，不大于目标的元素总费用增加其权重之和，右侧元素总费用减少其权重之和。累计权重达到一半时，继续向右已不会降低成本，之前向右则只会改善，故该点最优。

## Python 3 实现

```python
class Solution:
    def minCost(self, nums, cost):
        pairs = sorted(zip(nums, cost))
        need = (sum(cost) + 1) // 2
        for x, w in pairs:
            need -= w
            if need <= 0:
                target = x
                break
        return sum(abs(x - target) * w for x, w in pairs)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

权重恰好各占一半时可能有一段最优区间，取左边界即可。重复数值无需特意合并。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
