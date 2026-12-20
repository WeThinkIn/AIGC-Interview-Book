# 2540. 最小公共值

[力扣中国站原题](https://leetcode.cn/problems/minimum-common-value/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

找出两个升序数组中最小的公共值。

## 两个有序数组同步前进

从两边的首项开始比较，每次只移动数值较小一侧的指针。

## 为什么成立

较小项低于另一边所有未访问的数，不可能在余下部分匹配。第一次相等时，更小的候选均已排除。

## Python 3 实现

```python
class Solution:
    def getCommon(self, nums1, nums2):
        i = j = 0
        while i < len(nums1) and j < len(nums2):
            a, b = nums1[i], nums2[j]
            if a == b:
                return a
            if a < b:
                i += 1
            else:
                j += 1
        return -1
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

若有一个数组先走完仍未匹配，返回负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
