# 309. 买卖股票的最佳时机含冷冻期

[力扣中国站原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-with-cooldown/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-with-cooldown/submissions/764044109/)已核对 210/210 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 95.34%。 [查看同语言对比](../../官方判题.md)

每次卖出后第二天不能买入，求无限次合法买卖的最大利润。

## 把刚卖出与可买入的空仓日分开

维护持股、今天刚卖出、空仓且今天没有卖出三个余额。今天买入只能使用昨天已经休息的现金，今天卖出只能从昨天持股转移。

## 为什么成立

这三个状态按收盘时是否持股以及当天是否卖出划分全部方案。刚卖出的状态只能在下一天转入休息，从而恰好执行一天冷冻期。

## Python 3 实现

```python
class Solution:
    def maxProfit(self, prices):
        hold = -prices[0]
        sold = rest = 0
        for p in prices:
            hold, sold, rest = max(hold, rest - p), hold + p, max(sold, rest)
        return max(sold, rest)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

三个状态须同时更新。若先更新休息状态再买入，就可能使用昨天刚卖出的现金。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
