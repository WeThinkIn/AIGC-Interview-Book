# 1648. 销售价值减少的颜色球

[力扣中国站原题](https://leetcode.cn/problems/sell-diminishing-valued-colored-balls/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

每次出售一球得到其颜色当前库存数的收入，求满足订单数量的最大收入。

## 按库存高度批量结算等差价格

将库存从高到低排序。最前 i 种颜色降到相同高度后，批量出售到下一个库存层，完整的若干层用等差数列求和，余量按下一层单价计算。

## 为什么成立

每种颜色的后续价格严格递减。每次取当前最高价就能依次取到所有可用价格中的最大项，且不会违反先高后低的出售顺序。批量结算等价于逐球贪心。

## Python 3 实现

```python
class Solution:
    def maxProfit(self, inventory, orders):
        levels = sorted(inventory, reverse=True) + [0]
        total = 0
        for i in range(1, len(levels)):
            top, lower = levels[i - 1], levels[i]
            take = min(orders, (top - lower) * i)
            q, r = divmod(take, i)
            total += i * q * (2 * top - q + 1) // 2 + r * (top - q)
            orders -= take
            if not orders:
                break
        return total % 1000000007
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

相等库存之间没有可单独出售的高度差。订单可能在一层中途完成，余数也要结算。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
