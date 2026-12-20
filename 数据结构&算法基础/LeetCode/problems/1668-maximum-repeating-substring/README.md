# 1668. 最大重复子字符串

[力扣中国站原题](https://leetcode.cn/problems/maximum-repeating-substring/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

求把指定单词连续拼接多少次后仍是给定字符串的子串。

## 按起点对单词长度取模跟踪连续匹配

依次检查每个可能起点。按起点除以单词长度的余数分组，匹配时延长同组连续次数，否则清零。

## 为什么成立

同组相邻起点恰好相差一个完整单词长度，连续命中的片段首尾相接且没有重叠或空隙。所有起始偏移都被检查。

## Python 3 实现

```python
class Solution:
    def maxRepeating(self, sequence, word):
        m = len(word)
        ends = [0] * m
        best = 0
        for i in range(len(sequence) - m + 1):
            k = i % m
            if sequence.startswith(word, i):
                ends[k] += 1
                best = max(best, ends[k])
            else:
                ends[k] = 0
        return best
```

时间为 O(nm)，m 为单词长度，辅助空间为 O(m)。

## 边界与验证

单词更长或完全不出现时返回零。不同偏移的重叠匹配不能算成连续拼接。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 字符串匹配

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
