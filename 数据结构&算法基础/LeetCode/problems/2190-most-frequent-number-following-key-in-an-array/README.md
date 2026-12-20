# 2190. 数组中紧跟 key 之后出现最频繁的数字

[力扣中国站原题](https://leetcode.cn/problems/most-frequent-number-following-key-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

找到数组中最常紧跟指定值出现的数字。

## 只统计指定值的直接后继

遍历所有存在后继的位置，遇到指定值就统计下一位置的数字，最后取出现次数最多的键。

## 为什么成立

每个相邻有序对都只在它的起点被处理一次，留下的频数就是各个数字紧跟指定值的次数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def mostFrequent(self, nums, key):
        freq = Counter(nums[i + 1] for i in range(len(nums) - 1) if nums[i] == key)
        return freq.most_common(1)[0][0]
```

时间为 O(n)，辅助空间为 O(d)，d 为不同后继的个数。

## 边界与验证

最后一个位置没有后继，不参与统计。题目保证存在唯一答案。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
