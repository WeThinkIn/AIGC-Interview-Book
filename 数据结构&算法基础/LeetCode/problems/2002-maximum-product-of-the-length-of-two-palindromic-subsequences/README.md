# 2002. 两个回文子序列长度的最大乘积

[力扣中国站原题](https://leetcode.cn/problems/maximum-product-of-the-length-of-two-palindromic-subsequences/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

选两个下标不相交的回文子序列，使长度乘积最大。

## 在互补下标集合中分别求最长回文子序列

每个掩码保存其下标构成的串中的最长回文子序列长度。两端相等就配对，否则舍去其中一端。枚举互补集合并相乘。

## 为什么成立

相同首尾可以包住内部最优回文，若某回文仅选其中一端，也能把另一端的匹配移到边界而不缩短。首尾不同则至少舍一端。任何两条不交子序列都能分别放入某对互补集合，交换集合不影响乘积。

## Python 3 实现

```python
class Solution:
    def maxProduct(self, s):
        n = len(s)
        full = (1 << n) - 1
        best = [0] * (full + 1)
        for mask in range(1, full + 1):
            first = mask & -mask
            last = 1 << (mask.bit_length() - 1)
            if first == last:
                best[mask] = 1
            elif s[first.bit_length() - 1] == s[last.bit_length() - 1]:
                best[mask] = 2 + best[mask ^ first ^ last]
            else:
                best[mask] = max(best[mask ^ first], best[mask ^ last])
        return max(best[m] * best[full ^ m] for m in range(1 << n - 1))
```

时间为 O(2^n)，题中掩码至多十二位，辅助空间为 O(2^n)。

## 边界与验证

空集长度为零，单点长度为一。固定最高位归属即可让每对集合只计算一次。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 字符串 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
