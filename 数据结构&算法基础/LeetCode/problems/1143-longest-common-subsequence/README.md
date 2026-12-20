# 1143. 最长公共子序列

[中国站原题](https://leetcode.cn/problems/longest-common-subsequence/) · 多维动态规划 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/longest-common-subsequence/submissions/764031004/)已核对 51/51 个用例。运行时间 2 ms，击败 **99.98%**，内存 19 MB，击败 98.69%。 [查看同语言对比](../../官方判题.md)

求两个字符串最长公共子序列的长度，字符顺序要保持但位置不必连续。

## 用位集合保存 LCS 行的增量

把较短串的每个字符出现位置预先编码为位集合。动态规划某一行沿列方向只可能保持不变或加一，用 bits 的置位位置记录首次达到每个长度的列。加入一个新字符时，把它的所有匹配位置与旧 bits 合并。

## 为什么成立

将旧 bits 左移一位并补上最低位，给出了每个长度可以尝试的新起点。二进制减法从每个起点向更高位借位，直到遇到第一个可用候选，combined 与差值取反后的交集就保留各段第一个候选。它们恰好是新一行各长度最早达到的位置，置位总数即答案。m 为短串长，n 为长串长，d 为短串不同字符数。

## Python 3

```python
class Solution:
    def longestCommonSubsequence(self, text1, text2):
        if len(text1) > len(text2):
            text1, text2 = text2, text1
        positions = {}
        for i, ch in enumerate(text1):
            positions[ch] = positions.get(ch, 0) | (1 << i)
        # bits 中第 i 位记录当前 DP 行从第 i 列到下一列是否增加 1。
        bits = 0
        for ch in text2:
            combined = positions.get(ch, 0) | bits
            shifted = (bits << 1) | 1
            bits = combined & ~(combined - shifted)
        return bits.bit_count()
```

时间为 O((m+n)·⌈m/w⌉) 字操作，辅助空间为 O(d·⌈m/w⌉) 个机器字。

## 边界与验证

手推 abcde 和 ace 时，最终置位对应 a、c、e 三个位置。按 w 位的底层整数块计算开销，Python 大整数按位操作随短串长度增长。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 最长回文子串](../0005-longest-palindromic-substring/README.md) · [下一题 · 编辑距离](../0072-edit-distance/README.md)
