# 1955. 统计特殊子序列的数目

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-special-subsequences/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

统计由非空的全零段、全一段和全二段依次构成的子序列数量。

## 按末尾已完成的数字段累计子序列

维护各类以零、一、二结尾的合法前缀数量。遇到 x，原来以 x 结尾的每个前缀可以取或不取当前数，也能从上一类前缀开始新的 x 段。

## 为什么成立

三种转移按是否使用当前下标和此前末段类型互不重叠。零段可由空序列开始，一段和二段必须从上一个非空段接入，因而保证每段都存在。

## Python 3 实现

```python
class Solution:
    def countSpecialSubsequences(self, nums):
        dp = [0, 0, 0]
        for x in nums:
            dp[x] = (2 * dp[x] + (dp[x - 1] if x else 1)) % 1000000007
        return dp[2]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相同数字位于不同下标时应分别计数。每步都取模防止数字过大。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
