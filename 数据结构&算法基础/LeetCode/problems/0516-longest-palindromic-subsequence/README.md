# 516. 最长回文子序列

[力扣中国站原题](https://leetcode.cn/problems/longest-palindromic-subsequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/longest-palindromic-subsequence/submissions/764053287/)已核对 86/86 个用例。运行时间 5 ms，击败 **99.95%**，内存 19.1 MB，击败 95.31%。 [查看同语言对比](../../官方判题.md)

求字符串中最长回文子序列的长度。

## 用位集压缩最长公共子序列

把原串与逆序串求最长公共子序列。每一行只存相邻列的增量位，旧增量与当前字符的匹配位合并，再用移位和减法保留各段首次增长的位置。

## 为什么成立

回文子序列必然在两串中共同出现。反过来，一条公共子序列在原串上的两组对应下标分别递增与递减，从交叉点两侧取较长的一半并镜像，能得到至少同长的回文。每行的增量只有零和一，从旧行每次增长的下一列开始，新行最早在匹配处或旧增长处加一。二进制减法从段首借位到首个置位，因而只留下这个最早位置。

## Python 3 实现

```python
class Solution:
    def longestPalindromeSubseq(self, s):
        masks = {}
        for i, c in enumerate(reversed(s)):
            masks[c] = masks.get(c, 0) | (1 << i)
        bits = 0
        for c in s:
            matches = bits | masks[c]
            bits = matches & ~(matches - ((bits << 1) | 1))
        return bits.bit_count()
```

时间为 O(n⌈n/w⌉) 个机器字操作，辅助空间为 O(σ⌈n/w⌉) 个机器字，σ 为字符种数。

## 边界与验证

只需长度，不能把任意公共子序列直接当作回文。w 表示机器字位数，Python 大整数操作的耗时随位数增大。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
