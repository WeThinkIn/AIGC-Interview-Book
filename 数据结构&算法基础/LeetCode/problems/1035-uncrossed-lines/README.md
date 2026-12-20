# 1035. 不相交的线

[力扣中国站原题](https://leetcode.cn/problems/uncrossed-lines/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

在两行数组的相同数值间连线，每个位置最多使用一次且线段不能相交，求最多连线数。

## 按两行共同子序列的长度滚动递推

不相交要求两侧所选下标的相对顺序完全一致。转为最长公共子序列，将较短数组作为动态规划的列。

## 为什么成立

前缀末值相同可让某个最优解匹配它们，答案为更短的两个前缀加一。不同则至少要跳过一侧末项，取两种方案的较大值。

## Python 3 实现

```python
class Solution:
    def maxUncrossedLines(self, nums1, nums2):
        if len(nums2) > len(nums1):
            nums1, nums2 = nums2, nums1
        dp = [0] * (len(nums2) + 1)
        for a in nums1:
            diag = 0
            for j, b in enumerate(nums2, 1):
                up = dp[j]
                if a == b:
                    dp[j] = diag + 1
                elif dp[j - 1] > up:
                    dp[j] = dp[j - 1]
                diag = up
        return dp[-1]
```

时间为 O(mn)，辅助空间为 O(min(m,n))。

## 边界与验证

覆盖单行状态前要保存左上角的旧值。相同数字可出现多次，但不能重复使用同一个下标。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 最长公共子序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
