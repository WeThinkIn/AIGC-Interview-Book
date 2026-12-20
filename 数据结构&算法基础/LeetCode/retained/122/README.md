# 122. 买卖股票的最佳时机 II

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/122/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 跳过非上涨日，按完整的上升段结算

先找到一个局部低点，再沿非下降区间走到高点。买卖差等于这段的所有正涨幅之和，下降段空仓。每个交易日只向前经过一次，时间 O(n)，辅助空间 O(1)。

该 Python 3 版本已通过 3 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def maxProfit(self, prices):
        i = ans = 0
        end = len(prices) - 1
        while i < end:
            while i < end and prices[i] >= prices[i + 1]:
                i += 1
            floor = prices[i]
            while i < end and prices[i] <= prices[i + 1]:
                i += 1
            ans += prices[i] - floor
        return ans
```
