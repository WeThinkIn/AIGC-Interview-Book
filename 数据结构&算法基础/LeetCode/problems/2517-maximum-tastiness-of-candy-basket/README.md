# 2517. 礼盒的最大甜蜜度

[力扣中国站原题](https://leetcode.cn/problems/maximum-tastiness-of-candy-basket/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

从多件糖果中选出 k 件，希望任意两件的最小价格差尽可能大。

## 二分最小价差并尽早选择下一件

将价格排序，二分候选的最小间隔。从最便宜的开始，每次选第一个达到间隔要求的价格，检查能否选够 k 件。

## 为什么成立

排序后最小差只会出现在相邻选中项之间。把某个选中项提前到最早可用位置，不会挤占后续选择空间。因此贪心能选最多的项，且间隔越大越难满足，二分有效。

## Python 3 实现

```python
class Solution:
    def maximumTastiness(self, price, k):
        price.sort()
        lo = 0
        hi = (price[-1] - price[0]) // (k - 1)
        while lo < hi:
            gap = (lo + hi + 1) // 2
            count = 1
            last = price[0]
            for x in price:
                if x - last >= gap:
                    count += 1
                    last = x
                    if count == k:
                        break
            if count >= k:
                lo = gap
            else:
                hi = gap - 1
        return lo
```

时间为 O(n log n + n log(U+1))，U 为价格跨度，辅助空间为 O(n)，来自排序。

## 边界与验证

相同价格可以对应不同糖果，若必须选择相同价格，答案可为零。k 件之间至少有 k−1 段间隔。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
