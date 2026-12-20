# LCR 188. 买卖芯片的最佳时机

[力扣中国站原题](https://leetcode.cn/problems/gu-piao-de-zui-da-li-run-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

只允许先买后卖至多一次，求最大可得利润。

## 保存卖出日之前的最低买价

从左到右维护见过的最低价格。读到更低价时替换最低买价，否则计算以今天为卖出日的利润并更新历史最大值。

## 为什么成立

一旦确定卖出日，所有更高的历史买价都不可能优于最低买价。枚举每个卖出日就覆盖了所有可能的最优交易。

## Python 3 实现

```python
class Solution:
    def bestTiming(self, prices):
        if not prices:
            return 0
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

本地通过 2 组公开输入和 71 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
