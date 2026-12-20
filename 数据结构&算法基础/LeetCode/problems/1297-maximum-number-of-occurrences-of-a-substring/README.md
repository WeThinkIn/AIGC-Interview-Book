# 1297. 子串的最大出现次数

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-occurrences-of-a-substring/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

限定子串长度和不同字符种数，求满足条件的某个子串在原串中最多出现多少次。

## 只统计允许范围内的最短子串

只遍历长度恰好为 minSize 的全部窗口，检查不同字符种数后按字符串内容累计频次。

## 为什么成立

任一更长合法串的固定长度前缀都不含更多不同字母，每次原串出现也都会贡献一次前缀出现，因此最长频次一定可由最短长度取得。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def maxFreq(self, s, maxLetters, minSize, maxSize):
        freq = Counter()
        for i in range(len(s) - minSize + 1):
            w = s[i : i + minSize]
            if len(set(w)) <= maxLetters:
                freq[w] += 1
        return max(freq.values(), default=0)
```

时间为 期望 O(nL)，L 为最短长度，辅助空间为 O(uL)，u 为不同合法短串数。

## 边界与验证

相邻窗口可以重叠，每个不同起点都应计入。没有合法子串时返回零。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
