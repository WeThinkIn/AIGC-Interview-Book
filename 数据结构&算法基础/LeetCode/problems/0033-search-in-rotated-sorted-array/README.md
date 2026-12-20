# 33. 搜索旋转排序数组

[中国站原题](https://leetcode.cn/problems/search-in-rotated-sorted-array/) · 二分查找 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764029736/)已核对 198/198 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 82.65%。 [查看同语言对比](../../官方判题.md)

互异升序数组经过一次循环旋转，查找目标所在位置。

## 利用旋转后仍然有序的半区间

检查中点是否命中，再比较左端与中点，判断左半部分是否有序。若目标处于这个有序范围内，就保留它，否则搜索另一侧。右侧有序时做对称判断。

## 为什么成立

一次旋转至多产生一个下降断点。以中点切开后至少有一侧仍是有序段，互异条件让端点范围足以确定目标是否可能落在其中。每步排除一半区间。

## Python 3

```python
class Solution:
    def search(self, nums, target):
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] == target:
                return mid
            if nums[lo] <= nums[mid]:
                if nums[lo] <= target < nums[mid]:
                    hi = mid - 1
                else:
                    lo = mid + 1
            elif nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

左端和中点重合时要使用小于等于。若允许重复值，端点相等可能无法确定有序侧，需额外处理。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 在排序数组中查找元素的第一个和最后一个位置](../0034-find-first-and-last-position-of-element-in-sorted-array/README.md) · [下一题 · 寻找旋转排序数组中的最小值](../0153-find-minimum-in-rotated-sorted-array/README.md)
