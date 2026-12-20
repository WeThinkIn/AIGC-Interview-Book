# 4. 寻找两个正序数组的中位数

[中国站原题](https://leetcode.cn/problems/median-of-two-sorted-arrays/) · 二分查找 · 困难 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764029823/)已核对 2099/2099 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.4 MB，击败 27.37%。 [查看同语言对比](../../官方判题.md)

两个升序数组总长度非零，求合并后的中位数，不能线性扫描完整输入。

## 二分较短数组的分割位置

在短数组选左侧长度 i，另一个数组的左侧长度 j 随之确定，使左半边恰好有总数的一半向上取整。比较两个切口两侧的四个值，判断是否交叉有序。

## 为什么成立

左侧最大值不超过右侧最小值时，切口把全部数分为有序的两半。若短数组左边最大值越过另一边右界，i 必须减小，反向越界则增大 i。奇数取左侧最大值，偶数取两侧边界平均值。

## Python 3

```python
class Solution:
    def findMedianSortedArrays(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        m, n = len(nums1), len(nums2)
        half = (m + n + 1) // 2
        lo, hi = 0, m
        while lo <= hi:
            i = (lo + hi) // 2
            j = half - i
            a = nums1[i - 1] if i else float("-inf")
            b = nums1[i] if i < m else float("inf")
            c = nums2[j - 1] if j else float("-inf")
            d = nums2[j] if j < n else float("inf")
            if a > d:
                hi = i - 1
            elif c > b:
                lo = i + 1
            elif (m + n) % 2:
                return float(max(a, c))
            else:
                return (max(a, c) + min(b, d)) / 2
```

时间为 O(1 + log(min(m,n)+1)) 次比较，辅助空间为 O(1)。

## 边界与验证

切口可以落在数组两端，空侧用正负无穷代替。短数组为空时只需一次边界检查，两个数组不能同时为空。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 寻找旋转排序数组中的最小值](../0153-find-minimum-in-rotated-sorted-array/README.md) · [下一题 · 有效的括号](../0020-valid-parentheses/README.md)
