# 2311. 小于等于 K 的最长二进制子序列

[力扣中国站原题](https://leetcode.cn/problems/longest-binary-subsequence-less-than-or-equal-to-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

求原二进制字符串中数值不超过 k 的最长子序列，允许保留前导零。

## 保留所有零并从低位尽量选一

先计入所有零，从原串右端向左依位权尝试加入一。只检查 k 的有效位数，第一次加入后超过上限就停止。

## 为什么成立

若有一个零未选，可将它左侧最靠右的已选一换成这个零，数值只会变小。若左侧没有一，直接把零补在前面即可。因此总能保留所有零。固定一的个数时，越靠右的选择越小，依次取最右侧的一直到超限，就能得到最长子序列。

## Python 3 实现

```python
class Solution:
    def longestSubsequence(self, s, k):
        zeros = s.count("0")
        value = ones = 0
        for j in range(min(len(s), k.bit_length())):
            if s[-1 - j] == "1":
                value |= 1 << j
                if value > k:
                    break
                ones += 1
        return zeros + ones
```

时间为 O(n)，辅助空间为 O(1)，按题面整数范围。

## 边界与验证

当前一放不下时，左边任意一都不可能用更低的代价替代它。所有未选前缀中的零仍然能充当前导零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 记忆化 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
