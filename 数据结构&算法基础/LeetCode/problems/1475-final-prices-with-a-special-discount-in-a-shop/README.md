# 1475. 商品折扣后的最终价格

[力扣中国站原题](https://leetcode.cn/problems/final-prices-with-a-special-discount-in-a-shop/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

每件商品减去右侧第一件价格不高于它的商品价格，返回折后价。

## 单调栈寻找右侧首个不更高的价格

维护尚未找到折扣的商品下标，价格严格递增。当当前价格足够低时逐个结算栈顶商品的优惠。

## 为什么成立

栈中商品此前都没有遇到合适的价格，当前能让其出栈的价格正是右侧首个满足要求的价格。每个下标只进出栈一次。

## Python 3 实现

```python
class Solution:
    def finalPrices(self, prices):
        out = prices.copy()
        stack = []
        for i, x in enumerate(prices):
            while stack and prices[stack[-1]] >= x:
                j = stack.pop()
                out[j] -= x
            stack.append(i)
        return out
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

同价可以抵扣。没有合适商品的项维持原价，折扣条件依据原价判断。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
