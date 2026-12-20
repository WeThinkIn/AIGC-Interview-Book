# 122. 买卖股票的最佳时机 II

[力扣中国站原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-ii/submissions/764037343/)已核对 203/203 个用例。运行时间 1 ms，击败 **84.78%**，内存 20.1 MB，击败 84.70%。 [查看同语言对比](../../官方判题.md)

在最多持有一股且交易次数不限时，求最大收益。

## 累加相邻两天的正收益

把任意一段持仓的利润拆成相邻日差价，只累加上涨的差价。

## 为什么成立

每笔交易的利润是这段日差价的和，不会超过其中全部正差价之和。连续上涨的区间可由一笔交易实现，所以这个上界可达。

## Python 3 实现

```python
class Solution:
    def maxProfit(self, prices):
        profit = 0
        for i in range(1, len(prices)):
            gain = prices[i] - prices[i - 1]
            if gain > 0:
                profit += gain
        return profit
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

没有手续费和冷冻期才能直接累加。价格相同的两天贡献为零。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
