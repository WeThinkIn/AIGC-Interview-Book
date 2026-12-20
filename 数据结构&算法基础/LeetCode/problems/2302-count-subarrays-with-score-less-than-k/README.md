# 2302. 统计得分小于 K 的子数组数目

[力扣中国站原题](https://leetcode.cn/problems/count-subarrays-with-score-less-than-k/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

子数组得分等于长度乘以元素和，统计得分严格小于指定值的连续非空子数组。

## 按得分单调性维护最早合法左端

枚举窗口右端，累加新数。若当前得分达到阈值就持续从左端移除数字，直到满足严格不等式，答案增加窗口长度。

## 为什么成立

所有值均为正，减少长度同时也会减少总和。因此合法起点一定是连续的后缀，且右端增加时原来不合法的更早起点不会重新变合法。两指针各最多移动 n 次。

## Python 3 实现

```python
class Solution:
    def countSubarrays(self, nums, k):
        left = total = ans = 0
        for right, x in enumerate(nums, 1):
            total += x
            while total * (right - left) >= k:
                total -= nums[left]
                left += 1
            ans += right - left
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

得分等于阈值时也要缩窗。单个数字已经超限时窗口会变空，此时贡献为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
