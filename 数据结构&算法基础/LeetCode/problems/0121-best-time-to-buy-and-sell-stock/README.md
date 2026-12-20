# 121. 买卖股票的最佳时机

[中国站原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/) · 贪心算法 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764030170/)已核对 213/213 个用例。运行时间 24 ms，击败 **96.74%**，内存 28 MB，击败 92.83%。 [查看同语言对比](../../官方判题.md)

只允许先买后卖至多一次，求最大可得利润。

## 保存卖出日之前的最低买价

从左到右维护见过的最低价格。读到更低价时替换最低买价，否则计算以今天为卖出日的利润并更新历史最大值。

## 为什么成立

一旦确定卖出日，所有更高的历史买价都不可能优于最低买价。枚举每个卖出日就覆盖了所有可能的最优交易。

## Python 3

```python
class Solution:
    def maxProfit(self, prices):
        low = prices[0]
        best = 0
        for p in prices:
            if p < low:
                low = p
            elif p - low > best:
                best = p - low
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全程下跌时可以选择不交易，答案为零。不能直接用全局最高价减最低价，最低价可能发生在最高价之后。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 数据流的中位数](../0295-find-median-from-data-stream/README.md) · [下一题 · 跳跃游戏](../0055-jump-game/README.md)
