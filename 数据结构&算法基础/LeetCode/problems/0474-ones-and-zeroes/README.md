# 474. 一和零

[力扣中国站原题](https://leetcode.cn/problems/ones-and-zeroes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/ones-and-zeroes/submissions/764051340/)已核对 77/77 个用例。运行时间 379 ms，击败 **99.85%**，内存 19.3 MB，击败 63.13%。 [查看同语言对比](../../官方判题.md)

从二进制字符串中挑选尽量多的串，使零与一的总数分别不超过给定限制。

## 两种容量的零一背包

用二维表记录各预算组合下最多可选串数。统计当前串消耗的零和一，对预算的两个维度都倒序更新。

## 为什么成立

对每个串只有选和不选两种可能。选择它的方案来自扣除两种消耗后的旧状态再加一，倒序扫描保证不会再次用到本轮新值。

## Python 3 实现

```python
class Solution:
    def findMaxForm(self, strs, m, n):
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for word in strs:
            zero = word.count("0")
            one = len(word) - zero
            for i in range(m, zero - 1, -1):
                row = dp[i]
                prev = dp[i - zero]
                for j in range(n, one - 1, -1):
                    if prev[j - one] >= row[j]:
                        row[j] = prev[j - one] + 1
        return dp[m][n]
```

时间为 O(S+tmn)，t 为串数，S 为总字符数，辅助空间为 O(mn)。

## 边界与验证

某个串可能只包含一种字符，仍要把两个维度都按倒序处理。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 字符串 · 动态规划 · 背包问题

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
