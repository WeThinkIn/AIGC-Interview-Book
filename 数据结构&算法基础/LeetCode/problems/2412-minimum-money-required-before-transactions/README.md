# 2412. 完成所有交易的初始最少钱数

[力扣中国站原题](https://leetcode.cn/problems/minimum-money-required-before-transactions/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每笔交易先扣款再返现，求无论以哪种顺序执行都不会出现支付不足的最低初始资金。

## 累加全部净亏损并补足最坏交易的付款门槛

先把所有会亏钱的交易的净亏损求和。每一笔还可能需要额外的周转资金，取其付款额与返现金额的较小者，再在所有交易中取最大。

## 为什么成立

固定某笔交易，让其他亏损交易都排在它前面、获利交易都排在后面，就使此前资金减少最多。若它也亏钱，需要从总亏损中扣掉本笔净亏损再加付款额，恰好剩下返现作为额外需求。获利交易则需额外准备全额付款。

## Python 3 实现

```python
class Solution:
    def minimumMoney(self, transactions):
        loss = extra = 0
        for cost, cashback in transactions:
            if cost > cashback:
                loss += cost - cashback
                extra = max(extra, cashback)
            else:
                extra = max(extra, cost)
        return loss + extra
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

零亏损的交易仍可能要求先支付大额款项。需要覆盖所有可能顺序，因此取各笔资金需求的最大值。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
