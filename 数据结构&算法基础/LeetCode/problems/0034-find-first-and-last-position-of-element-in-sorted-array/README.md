# 34. 在排序数组中查找元素的第一个和最后一个位置

[中国站原题](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/) · 二分查找 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764029686/)已核对 88/88 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.4 MB，击败 38.90%。 [查看同语言对比](../../官方判题.md)

找出升序数组中目标值第一次和最后一次出现的位置，缺失时两项都返回 −1。

## 分别寻找等值段的左边界和右开边界

先用 bisect_left 定位第一个不小于目标的位置，确认命中后，从这里继续找第一个严格大于目标的位置，将其减一得到最右下标。

## 为什么成立

有序性保证所有等值项连续。下界之前全小于目标，上界之后全大于目标，两条边界中间只能是目标值。

## Python 3

```python
from bisect import bisect_left, bisect_right


class Solution:
    def searchRange(self, nums, target):
        lo = bisect_left(nums, target)
        if lo == len(nums) or nums[lo] != target:
            return [-1, -1]
        return [lo, bisect_right(nums, target, lo) - 1]
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

先二分命中一点再向两边线性扩展，在全相等输入上会退化成线性查找。空数组需先判下界是否越界。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 搜索二维矩阵](../0074-search-a-2d-matrix/README.md) · [下一题 · 搜索旋转排序数组](../0033-search-in-rotated-sorted-array/README.md)
