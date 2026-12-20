# 1160. 拼写单词

[力扣中国站原题](https://leetcode.cn/problems/find-words-that-can-be-formed-by-characters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

求能从给定字符集合中独立拼出的所有单词的总长度，每个字符在拼一个词时只能用一次。

## 逐词检查字母需求与可用字符差集

把字符表计数一次。对每个候选单词，用其需求减去可用计数，若没有正差值，就把长度累加到答案。

## 为什么成立

每个字母都能满足其重复次数时，按字符逐一取用就能拼出整个单词。任一字母短缺都不可能通过其他字母弥补。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def countCharacters(self, words, chars):
        supply = Counter(chars)
        return sum(len(w) for w in words if not Counter(w) - supply)
```

时间为 期望 O(S+Σ)，辅助空间为 O(Σ)。

## 边界与验证

各词独立使用同一份字符表，不在词与词之间扣减。S 为总字符数，Σ 为字母表大小。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
