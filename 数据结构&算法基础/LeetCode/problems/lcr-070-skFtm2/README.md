# LCR 070. 有序数组中的单一元素

[力扣中国站原题](https://leetcode.cn/problems/skFtm2/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在其余元素都连续出现两次的有序数组中找到只出现一次的元素。

## 用异或一定位原配对下标

将零和一、二和三依次视为自然配对。中点与中点异或一的位置相等，说明单独出现的数还在右侧。

## 为什么成立

单一元素出现以前，所有自然配对均相等。单一元素占去一个位置后，后面的相同元素跨越自然配对边界，原配对都不相等。

## Python 3 实现

```python
class Solution:
    def singleNonDuplicate(self, nums):
        lo, hi = 0, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] == nums[mid ^ 1]:
                lo = mid + 1
            else:
                hi = mid
        return nums[lo]
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

循环内中点严格小于最后下标，因此异或一得到的下标也合法。只剩一个数时直接返回。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
