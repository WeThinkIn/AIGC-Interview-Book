# 1636. 按照频率将数组升序排序

[力扣中国站原题](https://leetcode.cn/problems/sort-array-by-increasing-frequency/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

将整数按出现次数从少到多排列，频次相同时按数值从大到小排列。

## 先按频率升序再按数值降序排列

统计各值的总频率，以频率和数值的相反数作为排序键。

## 为什么成立

升序二元组把频率较低的数排在前面，若第一项相等则相反数较小的原值更大。所有副本使用相同键。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def frequencySort(self, nums):
        count = Counter(nums)
        return sorted(nums, key=lambda x: (count[x], -x))
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

允许负数，取相反数后仍能正确逆转大小次序。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
