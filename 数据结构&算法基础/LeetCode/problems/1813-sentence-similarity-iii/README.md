# 1813. 句子相似性 III

[力扣中国站原题](https://leetcode.cn/problems/sentence-similarity-iii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

判断能否给其中一个句子插入一段连续的单词，使两个句子相同。

## 从两头检查较短句子的全部单词

先尽量匹配两句的相同前缀，再从末尾匹配未被前缀覆盖的短句单词。检查短句是否全部匹配。

## 为什么成立

一次插入只会在长句中留下一个额外的连续段，所以短句应能拆成相同的前缀与后缀。尽量延长前缀只会减少后缀仍需匹配的词，不会丢失解。

## Python 3 实现

```python
class Solution:
    def areSentencesSimilar(self, sentence1, sentence2):
        a, b = sentence1.split(), sentence2.split()
        if len(a) > len(b):
            a, b = b, a
        i = 0
        while i < len(a) and a[i] == b[i]:
            i += 1
        j = 0
        while j < len(a) - i and a[-1 - j] == b[-1 - j]:
            j += 1
        return i + j == len(a)
```

时间为 O(m+n)，辅助空间为 O(m+n)。

## 边界与验证

允许在开头或末尾插入，也允许两句本来就相同。按整词匹配，区分大小写。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
