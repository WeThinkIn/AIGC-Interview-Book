# 1458. 两个子序列的最大点积

[力扣中国站原题](https://leetcode.cn/problems/max-dot-product-of-two-subsequences/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

从两个数组中各选一个等长非空子序列，使对应位置的乘积之和最大。

## 按两段前缀维护非空配对的最大点积

每个前缀状态可跳过任一末项，或把两个末项配成一对。若选择配对，就在当前乘积上追加左上角状态中的正收益。

## 为什么成立

两个末项同时选中时必定互相配对，删除后得到更短前缀的合法方案。其余情形至少有一个末项被跳过，转移覆盖所有可能。

## Python 3 实现

```python
class Solution:
    def maxDotProduct(self, nums1, nums2):
        if len(nums1) < len(nums2):
            nums1, nums2 = nums2, nums1
        dp = [-float("inf")] * (len(nums2) + 1)
        for x in nums1:
            diag = -float("inf")
            for j, y in enumerate(nums2, 1):
                up = dp[j]
                value = x * y + max(0, diag)
                dp[j] = max(up, dp[j - 1], value)
                diag = up
        return dp[-1]
```

时间为 O(mn)，辅助空间为 O(min(m,n))。

## 边界与验证

空前缀不可构成答案，应初始化为负无穷。只有已经选定当前一对时才允许不沿用之前的配对。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 最长公共子序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
