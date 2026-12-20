# 1027. 最长等差数列

[力扣中国站原题](https://leetcode.cn/problems/longest-arithmetic-subsequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

从原数组中保留若干下标递增的元素，求最长等差子序列长度。

## 按末项数值与公差合并子序列状态

用数值 x 和公差 d 作为状态。读到新值 x 后，依次考察前面出现过的每个值 y，以 d=x−y 继续相应序列。

## 为什么成立

末值和公差相同的序列在未来能接入的元素相同，较长者占优。固定 x 与 d 后前驱 y 唯一，前驱的最优长度不会降低，因此新结果可以直接覆盖旧值。

## Python 3 实现

```python
class Solution:
    def longestArithSeqLength(self, nums):
        dp = {}
        best = 1
        for x in nums:
            row = dp.get(x, {})
            for y, prev in dp.items():
                d = x - y
                length = prev.get(d, 1) + 1
                row[d] = length
                if length > best:
                    best = length
            dp[x] = row
        return best
```

时间为 O(nu)，辅助空间为 O(u²)。

## 边界与验证

u 为不同值的数量。公差为零时只能使用之前出现的相同值，第一次出现新值时不能把它自己算两次。

本地通过 3 组公开输入和 432 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 二分查找 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
