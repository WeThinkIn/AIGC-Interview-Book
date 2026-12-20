# 4139. 质数差的最长子序列 I

[力扣中国站原题](https://leetcode.cn/problems/longest-subsequence-with-prime-differences-i/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4101-4200.md)

相邻两个所选下标的差必须是质数，求最多可以选择多少个元素。

## 用最小质数构造最长序列

取下标 0、2、4、6……，相邻差恰好都是最小质数 2。只需返回 (n+1) 整除 2。

## 为什么成立

若选 k 个数，最后一个下标至少为 2(k−1)，又不能超过 n−1，所以 k 至多为 ⌈n/2⌉。偶数下标的构造达到了这个上界。

## Python 3 实现

```python
class Solution:
    def longestGoodSubsequence(self, nums: list[int]) -> int:
        # 最小质数 2 已经能达到长度上界。
        return (len(nums) + 1) // 2
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

这一问限制的是下标差。即便数组中的值都相同，长度为 5 时照样能选 3 个。

本地通过 2 组公开输入和 210 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
