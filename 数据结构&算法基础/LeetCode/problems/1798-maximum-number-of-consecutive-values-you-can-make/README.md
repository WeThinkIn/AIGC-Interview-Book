# 1798. 你能构造出连续值的最大数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-consecutive-values-you-can-make/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

硬币各可使用一次，求从零开始能连续凑出的金额个数。

## 持续扩展从零开始的连续可达金额

从小到大处理硬币，令 end 为尚不能凑出的首个值。若新面额不超过 end，就把 end 增加该面额，否则停止。

## 为什么成立

已能覆盖零到 end−1 时，使用新硬币可覆盖 x 到 end−1+x。若 x≤end 两段相连，且已有硬币总和恰好达到新上界。若 x 更大，后续硬币都无法填补 end。

## Python 3 实现

```python
class Solution:
    def getMaximumConsecutive(self, coins):
        end = 1
        for x in sorted(coins):
            if x > end:
                break
            end += x
        return end
```

时间为 O(n log n)，辅助空间为 O(n)，用于排序。

## 边界与验证

空集能凑出零，所以初值为一。相同面额的多枚硬币要分别使用。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
