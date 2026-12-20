# 188. 买卖股票的最佳时机 IV

[力扣中国站原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-iv/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-iv/submissions/764039350/)已核对 211/211 个用例。运行时间 15 ms，击败 **99.56%**，内存 19.1 MB，击败 80.63%。 [查看同语言对比](../../官方判题.md)

最多完成 k 次买卖且任一时刻只能持有一股，求最大收益。

## 按交易上限维护持股与空仓余额

第 j 次买入可由至多 j−1 次交易后的空仓余额减去今日价格得到，卖出则由对应持仓余额加回价格。若 k 达到天数的一半，直接累加每日正差价。

## 为什么成立

每次买入或卖出只由合法的前一阶段转入，也可以什么都不做。逐日取最大值能覆盖所有交易方案。同一天的连续操作没有额外收益。

## Python 3 实现

```python
class Solution:
    def maxProfit(self, k, prices):
        if k == 0 or not prices:
            return 0
        n = len(prices)
        if k >= n // 2:
            return sum(max(0, prices[i] - prices[i - 1]) for i in range(1, n))
        cash = [0] * (k + 1)
        hold = [-prices[0]] * (k + 1)
        for p in prices:
            for j in range(1, k + 1):
                if cash[j - 1] - p > hold[j]:
                    hold[j] = cash[j - 1] - p
                if hold[j] + p > cash[j]:
                    cash[j] = hold[j] + p
        return cash[k]
```

时间为 O(nk)，上限足够大时为 O(n)，辅助空间为 O(k)，上限足够大时为 O(1)。

## 边界与验证

持股余额初值为首日价格的相反数。返回空仓余额，避免将手中股票误算为已实现利润。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
