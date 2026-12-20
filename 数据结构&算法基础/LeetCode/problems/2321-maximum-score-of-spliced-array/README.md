# 2321. 拼接数组的最大分数

[力扣中国站原题](https://leetcode.cn/problems/maximum-score-of-spliced-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

可以交换两个数组同一段下标范围内的元素，求交换后较大的数组和最多能达到多少。

## 同时维护两个方向的最大连续增益

用第二个数组减第一个数组得到每个位置对第一组的收益，反过来就是第二组的收益。一次扫描分别求两个方向的最大连续和，加回对应原总和。

## 为什么成立

固定要优化的数组，交换某段带来的改变恰是对应差值序列的区间和。任一最终最优值必由两个数组中的一个取得，因此两个独立最大值再取较大即可。

## Python 3 实现

```python
class Solution:
    def maximumsSplicedArray(self, nums1, nums2):
        gain1 = gain2 = best1 = best2 = 0
        for x, y in zip(nums1, nums2):
            d = y - x
            gain1 = max(0, gain1 + d)
            gain2 = max(0, gain2 - d)
            if gain1 > best1:
                best1 = gain1
            if gain2 > best2:
                best2 = gain2
        return max(sum(nums1) + best1, sum(nums2) + best2)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

允许不交换，负的连续收益可以立刻舍弃，两个方向的初始最优增益都为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
