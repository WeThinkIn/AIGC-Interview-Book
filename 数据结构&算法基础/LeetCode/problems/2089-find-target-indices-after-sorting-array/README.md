# 2089. 找出数组排序后的目标下标

[力扣中国站原题](https://leetcode.cn/problems/find-target-indices-after-sorting-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

求数组非递减排序后，所有等于目标值的位置。

## 用较小值和相等值的个数直接确定下标

统计严格小于目标的项数及等于目标的项数。从前者开始，生成长度为后者的连续下标范围。

## 为什么成立

排序后所有小于目标的值位于目标之前，所有相等值紧邻出现，因此无需实际排序就能确定位置。

## Python 3 实现

```python
class Solution:
    def targetIndices(self, nums, target):
        left = sum(x < target for x in nums)
        return list(range(left, left + nums.count(target)))
```

时间为 O(n)，辅助空间为 O(1)，不计返回列表。

## 边界与验证

没有目标时生成空列表。下标从零开始。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
