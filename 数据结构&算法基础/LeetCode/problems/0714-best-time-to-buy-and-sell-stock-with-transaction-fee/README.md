# 714. 买卖股票的最佳时机含手续费

[力扣中国站原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-with-transaction-fee/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-with-transaction-fee/submissions/764154709/)已核对 45/45 个用例。运行时间 48 ms，击败 **92.50%**，内存 25.8 MB，击败 79.16%。 [查看同语言对比](../../官方判题.md)

不限交易次数，每轮买卖扣一次手续费，求最终最大收益。

## 持股与空仓各保留一个最大收益

每天只维护手里有一股和没有股票时的最大收益。卖出时扣手续费，买入时只扣价格。

## 为什么成立

每天结束时的最优状态只能来自昨天同一状态，或今天完成一次买卖。使用刚更新的空仓值买入也安全，因为当天卖出再买回只会多扣一次非负手续费。

## Python 3 实现

```python
class Solution:
    def maxProfit(self, prices, fee):
        cash = 0
        hold = -prices[0]
        for p in prices:
            cash = max(cash, hold + p - fee)
            hold = max(hold, cash - p)
        return cash
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

手续费只收一次。按最终空仓收益作答，不必为了交易而强制卖出亏损股票。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
