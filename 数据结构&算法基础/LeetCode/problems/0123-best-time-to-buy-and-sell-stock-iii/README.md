# 123. 买卖股票的最佳时机 III

[力扣中国站原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-iii/submissions/764037418/)已核对 214/214 个用例。运行时间 45 ms，击败 **99.93%**，内存 30.2 MB，击败 98.71%。 [查看同语言对比](../../官方判题.md)

最多进行两笔不重叠的股票交易，求可获得的最大利润。

## 两笔交易的四个现金余额

依次维护首次买入、首次卖出、第二次买入、第二次卖出后可能保有的最大现金。每个状态可沿用昨天的余额，也可由前一状态按今日价格转换。

## 为什么成立

任何合法方案都沿着四个阶段向前。每次取两种来源的最大值便保留了所有可能方案中的最优余额。同一天买入再卖出只会产生零收益。

## Python 3 实现

```python
class Solution:
    def maxProfit(self, prices):
        buy1 = buy2 = -prices[0]
        sell1 = sell2 = 0
        for p in prices:
            if -p > buy1:
                buy1 = -p
            if buy1 + p > sell1:
                sell1 = buy1 + p
            if sell1 - p > buy2:
                buy2 = sell1 - p
            if buy2 + p > sell2:
                sell2 = buy2 + p
        return sell2
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

两次卖出初值都为零，因此可以少做交易。第二次买入时要计入第一笔利润。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
