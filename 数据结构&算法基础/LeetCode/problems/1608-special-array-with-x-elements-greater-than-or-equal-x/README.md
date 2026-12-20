# 1608. 特殊数组的特征值

[力扣中国站原题](https://leetcode.cn/problems/special-array-with-x-elements-greater-than-or-equal-x/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

找出使数组中恰有 x 个数不小于 x 的非负整数，若不存在返回负一。

## 按候选上限截断后求频次后缀

候选不超过数组长度，将更大的值归到最后一桶。按候选从大到小累加频次，比较当前计数与候选本身。

## 为什么成立

后缀累计量恰是满足下界的元素个数。下界降低时累计量只增不减，首次超过候选后不可能重新相等。

## Python 3 实现

```python
class Solution:
    def specialArray(self, nums):
        n = len(nums)
        bins = [0] * (n + 1)
        for x in nums:
            bins[min(n, x)] += 1
        total = 0
        for k in range(n, 0, -1):
            total += bins[k]
            if total == k:
                return k
            if total > k:
                break
        return -1
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

数组非空且值非负，零不可能是答案。x 可以不在原数组中。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
