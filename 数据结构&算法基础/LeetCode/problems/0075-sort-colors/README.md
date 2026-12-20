# 75. 颜色分类

[中国站原题](https://leetcode.cn/problems/sort-colors/) · 技巧 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/sort-colors/submissions/764031235/)已核对 90/90 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 98.62%。 [查看同语言对比](../../官方判题.md)

把只含 0、1、2 的数组原地排成三段。

## 用三个指针维护已分区与未知区

维护左边界 lo、扫描位置 i 和右边界 hi。遇到 0 把它送往左边界，遇到 1 直接跳过，遇到 2 则与未知区最右端交换并收缩右边界。

## 为什么成立

每次循环开始时，lo 左侧全为 0，lo 到 i 之前全为 1，hi 右侧全为 2。每步都能让未知区缩小一个元素，结束时三个区域自然有序。

## Python 3

```python
class Solution:
    def sortColors(self, nums):
        lo = i = 0
        hi = len(nums) - 1
        while i <= hi:
            if nums[i] == 2:
                nums[i], nums[hi] = nums[hi], nums[i]
                hi -= 1
            else:
                if nums[i] == 0:
                    nums[lo], nums[i] = nums[i], nums[lo]
                    lo += 1
                i += 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

从右侧换回的值还没检查，遇到 2 后不能立刻递增 i。输入 [1,2,0] 可以暴露这个错误。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 多数元素](../0169-majority-element/README.md) · [下一题 · 下一个排列](../0031-next-permutation/README.md)
