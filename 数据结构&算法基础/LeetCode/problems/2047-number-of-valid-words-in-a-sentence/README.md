# 2047. 句子中的有效单词数

[力扣中国站原题](https://leetcode.cn/problems/number-of-valid-words-in-a-sentence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

统计句子中符合要求的词，不能有数字，仅允许一个夹在字母之间的连字符和一个末尾标点。

## 按空白切词，整词匹配字母、连字符和末尾标点

按空白切分，逐词匹配可选的字母段、可选的连字符与后续字母、可选的末尾标点。用 fullmatch 保证匹配整词。

## 为什么成立

连字符和后续字母段一起出现，且前面必须已有非空字母段。末尾标点只可能出现在最后，匹配中没有数字位置，恰好覆盖合法形式。

## Python 3 实现

```python
import re


class Solution:
    def countValidWords(self, sentence):
        valid = re.compile(r"(?:[a-z]+(?:-[a-z]+)?)?[!.,]?")
        return sum(valid.fullmatch(word) is not None for word in sentence.split())
```

时间为 O(n)，辅助空间为 O(n) 含切词。

## 边界与验证

题目允许单独的标点。split 会忽略连续空格，不会把空字符串当成实际单词。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
