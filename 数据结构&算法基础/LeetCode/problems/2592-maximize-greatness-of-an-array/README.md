# 2592. 最大化数组的伟大值

[力扣中国站原题](https://leetcode.cn/problems/maximize-greatness-of-an-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

把数组重新排列，求有多少位置能够严格大于原位置的值。

## 利用最高频次确定可严格增大的位置数

统计最高频次 f，返回数组长度减 f。构造时可以按原值排序，将排序后的值向前循环移动 f 位再还原下标。

## 为什么成立

取出现 f 次的一个值。成功配对中，原值小于它的对数至多是更小项的数量，其余成功配对须消耗更大项，合计至多 n 减 f。排序中相隔 f 个下标的两数必不同，平移构造恰达到上界。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def maximizeGreatness(self, nums):
        return len(nums) - max(Counter(nums).values())
```

时间为 O(n) 期望时间，辅助空间为 O(u)，u 为不同值数。

## 边界与验证

全体相同时无法严格增大任何位置。只求数量，无须实际排序。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
