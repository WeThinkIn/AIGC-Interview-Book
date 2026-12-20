# 1312. 让字符串成为回文串的最少插入次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-insertion-steps-to-make-a-string-palindrome/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

求在任意位置插入字符使字符串成为回文的最少次数。

## 用位集计算最长回文子序列长度

原串与逆串的最长公共子序列长度等于最长回文子序列长度。用每行相邻前缀长度是否增加的位集表示公共子序列动态规划，最后用原长减去置位数。

## 为什么成立

设旧行中每次长度上升的位置是各长度最早的终点。新行的下一处上升可以保留原终点，或在前一终点之后选择最早的匹配字符。将候选位并入 x，从各段起点做减法，借位在遇到首个候选时停止，掩码只留下这些位置。两端相等时可直接配对，否则需补一端，区间递推等价于长度减去最长回文子序列。

## Python 3 实现

```python
class Solution:
    def minInsertions(self, s):
        masks = {}
        for i, c in enumerate(reversed(s)):
            masks[c] = masks.get(c, 0) | 1 << i
        row = 0
        for c in s:
            x = row | masks[c]
            row = x & ~(x - ((row << 1) | 1))
        return len(s) - row.bit_count()
```

时间为 O(n⌈n/w⌉)，w 为机器字位数，辅助空间为 O(⌈n/w⌉)，字母表固定。

## 边界与验证

位零代表逆串首字符。左移后补一确保第一段从零位置开始。重复字符不会在同一轮被匹配两次。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
