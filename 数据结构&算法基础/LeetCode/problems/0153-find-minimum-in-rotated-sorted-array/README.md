# 153. 寻找旋转排序数组中的最小值

[中国站原题](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/) · 二分查找 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/submissions/764029784/)已核对 150/150 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 38.18%。 [查看同语言对比](../../官方判题.md)

互异升序数组经过旋转，找出最小元素。

## 比较中点和右端来保留最小值

维护闭区间。中点比右端大时，下降断点一定在中点右侧，左端移到 mid+1。否则右半段有序，令右端收缩到 mid。

## 为什么成立

若右半段跨过断点，最小值只能出现在断点右侧。若没有跨过，右端到中点之间的值都不小于中点。两种更新都保留了至少一个最小值。

## Python 3

```python
class Solution:
    def findMin(self, nums):
        lo, hi = 0, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] > nums[hi]:
                lo = mid + 1
            else:
                hi = mid
        return nums[lo]
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

第二种更新不能写成 mid−1，中点本身可能就是最小值。没有发生有效旋转时最终会收敛到下标零。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 搜索旋转排序数组](../0033-search-in-rotated-sorted-array/README.md) · [下一题 · 寻找两个正序数组的中位数](../0004-median-of-two-sorted-arrays/README.md)
