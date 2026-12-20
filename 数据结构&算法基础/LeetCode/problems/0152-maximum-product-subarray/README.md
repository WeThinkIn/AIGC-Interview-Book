# 152. 乘积最大子数组

[中国站原题](https://leetcode.cn/problems/maximum-product-subarray/) · 动态规划 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/maximum-product-subarray/submissions/764030733/)已核对 192/192 个用例。运行时间 3 ms，击败 **97.02%**，内存 19.4 MB，击败 98.90%。 [查看同语言对比](../../官方判题.md)

寻找乘积最大的非空连续子数组，输入可以含有负数和零。

## 同时保留最大与最小的结尾乘积

每一步分别保存以上一位置结尾的最大、最小乘积。当前值为负时，先交换二者，因为乘以负数会翻转大小关系。然后在延长旧段与仅取当前值之间更新。

## 为什么成立

所有以当前位置结束的乘积都来自前一位置的某个乘积乘以当前数，或当前数本身。乘法单调或反向单调，所以只需要两个极值。对每个位置的局部最大值再取全局最大。

## Python 3

```python
class Solution:
    def maxProduct(self, nums):
        high = low = 1
        best = nums[0]
        for x in nums:
            if x < 0:
                high, low = low, high
            high = max(x, x * high)
            low = min(x, x * low)
            if high > best:
                best = high
        return best
```

时间为 O(n)，辅助空间为 O(1) 个整数。

## 边界与验证

只维护最大值会漏掉两个负数相乘的情况，例如 [−2,3,−4]。遇到零时递推自然允许下一步重新开始。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 最长递增子序列](../0300-longest-increasing-subsequence/README.md) · [下一题 · 分割等和子集](../0416-partition-equal-subset-sum/README.md)
