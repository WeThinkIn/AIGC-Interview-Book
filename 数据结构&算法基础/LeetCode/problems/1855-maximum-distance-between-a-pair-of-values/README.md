# 1855. 下标对中的最大距离

[力扣中国站原题](https://leetcode.cn/problems/maximum-distance-between-a-pair-of-values/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

两数组都按非递增顺序排列，求满足 i≤j 且第一数组第 i 项不大于第二数组第 j 项的最大 j−i。

## 为每个右端点维护最早可用左下标

从左到右扫描第二数组，移动第一数组的指针直到满足数值关系。用当前最早可行下标计算距离，指针耗尽则结束。

## 为什么成立

第二数组只会变小，先前因数值过大而排除的下标以后也不可用。对每个 j 选最早满足数值约束的位置，若不超过 j 就给出该 j 的最大距离。

## Python 3 实现

```python
class Solution:
    def maxDistance(self, nums1, nums2):
        i = ans = 0
        for j, x in enumerate(nums2):
            while i < len(nums1) and nums1[i] > x:
                i += 1
            if i == len(nums1):
                break
            ans = max(ans, j - i)
        return ans
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

i 大于 j 时本轮没有合法配对，负距离不会覆盖初始零。两个数组长度可不同。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
