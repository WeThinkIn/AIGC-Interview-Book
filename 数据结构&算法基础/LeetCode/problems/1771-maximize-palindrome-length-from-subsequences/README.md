# 1771. 由子序列构造的最长回文串的长度

[力扣中国站原题](https://leetcode.cn/problems/maximize-palindrome-length-from-subsequences/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

从两个字符串中各取非空子序列，按原顺序连接成尽可能长的回文串。

## 只用跨越两串的回文外层更新答案

在拼接串上计算区间最长回文子序列。两端相同时用内部最优长度加二，不同时取跳过任一端的较大值。只在相同的两端分属两串时更新最终答案。

## 为什么成立

合法回文的最外侧一定分别来自第一个串和第二个串。固定这对相同字符后，中间可以任意选择回文子序列，所以区间最优值正好可用，枚举全部外层即可。

## Python 3 实现

```python
class Solution:
    def longestPalindrome(self, word1, word2):
        s = word1 + word2
        h, n = len(word1), len(s)
        dp = [1] * n
        best = 0
        for i in range(n - 2, -1, -1):
            inner = 0
            x = s[i]
            for j in range(i + 1, n):
                old = dp[j]
                if x == s[j]:
                    dp[j] = inner + 2
                    if i < h <= j and dp[j] > best:
                        best = dp[j]
                elif dp[j - 1] > old:
                    dp[j] = dp[j - 1]
                inner = old
        return best
```

时间为 O((m+n)²)，辅助空间为 O(m+n)。

## 边界与验证

两串没有共同字符时返回零。内层为空时外层一对本身就是长度二的回文。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
