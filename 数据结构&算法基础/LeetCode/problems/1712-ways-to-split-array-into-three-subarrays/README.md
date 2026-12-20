# 1712. 将数组分成三个子数组的方案数

[力扣中国站原题](https://leetcode.cn/problems/ways-to-split-array-into-three-subarrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

把非负数组切成左中右三个非空连续段，要求段和非递减，统计切法。

## 用两个单调指针维护第二切点的可行范围

固定第一切点 i。若第二切点为 j，前缀和需满足 P[j]≥2P[i] 且 2P[j]≤P[n]+P[i]。分别找到首个达到下界和首个超过上界的位置。

## 为什么成立

由左段不大于中段、中段不大于右段可直接推出两个条件。数组非负使前缀与两个界限均不下降，两个切点边界只需向右移动，区间长度就是当前贡献。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def waysToSplit(self, nums):
        p = list(accumulate(nums, initial=0))
        n = len(nums)
        ans = 0
        a = b = 2
        for i in range(1, n - 1):
            if 3 * p[i] > p[n]:
                break
            a = max(a, i + 1)
            while a < n and p[a] < 2 * p[i]:
                a += 1
            b = max(b, a)
            while b < n and 2 * p[b] <= p[n] + p[i]:
                b += 1
            ans += b - a
        return ans % 1000000007
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

三个区间均非空，第二切点最大为 n−1。大量零使前缀和重复，两个不等号都允许取等。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
