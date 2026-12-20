# 2144. 打折购买糖果的最小开销

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-of-buying-candies-with-discount/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

每买两件可免费拿一件不比两件中任一件更贵的糖果，求买齐所需最少金额。

## 从高到低每三件免掉第三件

按价格从高到低排序，每三件组成一组，免掉组内的第三件。从原总价扣除所有免单价格。

## 为什么成立

若第 j 贵的免费糖果价格为 p，就至少要有 j 件免费品和 2j 件付款商品价格不低于 p。它的价格至多等于排序后第 3j 件的价格，按顺序分组恰好达到所有上界。

## Python 3 实现

```python
class Solution:
    def minimumCost(self, cost):
        cost.sort(reverse=True)
        return sum(cost) - sum(cost[2::3])
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

最后剩余一件或两件均需付费，相同价格也可以配成一组。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
