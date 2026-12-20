# 2475. 数组中不等三元组的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-unequal-triplets-in-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

统计下标严格递增且三个元素值两两不同的三元组数目。

## 按三种不同取值所在的组计算贡献

把相同数归为一组，以任意固定顺序遍历频数。将当前组作为三种取值中间的一组，分别从之前、当前和之后的组里各选一个位置。

## 为什么成立

任意三种不同取值按组顺序恰好有一个中间组，三边位置选择可以独立相乘。选出三下标后只有一种递增排列，因此每个符合要求的三元组恰好计算一次。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def unequalTriplets(self, nums):
        left = total = 0
        right = len(nums)
        for c in Counter(nums).values():
            right -= c
            total += left * c * right
            left += c
        return total
```

时间为 O(n)，辅助空间为 O(d)，d 为不同值个数。

## 边界与验证

分组顺序与原始下标顺序可以不同。取值种类少于三时所有贡献自然为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
