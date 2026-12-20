# 1887. 使数组元素相等的减少操作次数

[力扣中国站原题](https://leetcode.cn/problems/reduction-operations-to-make-the-array-elements-equal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

每次把一个当前最大值降到第二大的不同值，求让数组所有数相等需要多少次。

## 按不同数值的升序名次计算下降次数

统计每个值的频次，将不同的值从小到大排好。第 i 个不同值从零计数，每个副本必须下降 i 级。

## 为什么成立

只要还有更大值，较小的已有层级就不会被移除。每次操作恰好使一个元素的层级下降一，所有元素最终都必须到达最小值，所以初始层级总和就是操作数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def reductionOperations(self, nums):
        counts = Counter(nums)
        return sum(i * counts[x] for i, x in enumerate(sorted(counts)))
```

时间为 O(n+u log u) 期望，u 为不同值数，辅助空间为 O(u)。

## 边界与验证

最小值无需操作，重复的最大值仍需逐个降低。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
