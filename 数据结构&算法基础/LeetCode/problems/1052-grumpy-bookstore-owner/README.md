# 1052. 爱生气的书店老板

[力扣中国站原题](https://leetcode.cn/problems/grumpy-bookstore-owner/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

老板可选择一段连续时间保持好心情，求最多能让多少顾客满意。

## 把稳定满意人数与可挽回人数分开

原本满意的顾客直接加到底数。在固定长度的滑动窗口中只累计原本不满意的顾客，记录窗口能增加的最大人数。

## 为什么成立

一次选择只会改变窗口内原本不满意顾客的状态，因此最优选择恰好对应增量最大的窗口。

## Python 3 实现

```python
class Solution:
    def maxSatisfied(self, customers, grumpy, minutes):
        base = gain = best = 0
        for i, x in enumerate(customers):
            if not grumpy[i]:
                base += x
            else:
                gain += x
            if i >= minutes and grumpy[i - minutes]:
                gain -= customers[i - minutes]
            if gain > best:
                best = gain
        return base + best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

增量非负，开头暂时不足长度的窗口不会比补齐后更优。持续时间等于全天时所有人都满意。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
