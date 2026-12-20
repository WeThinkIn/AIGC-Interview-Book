# 1455. 检查单词是否为句中其他单词的前缀

[力扣中国站原题](https://leetcode.cn/problems/check-if-a-word-occurs-as-a-prefix-of-any-word-in-a-sentence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

返回句中第一个以给定字符串为前缀的单词位置。

## 按原顺序查找首个匹配前缀

按空格拆分单词，并从一开始编号。顺序判断每个词的起始部分，找到首个匹配立即返回。

## 为什么成立

按原顺序考察确保第一个匹配位置之前的所有单词都不满足要求。仅检查开头可排除中间出现的子串。

## Python 3 实现

```python
class Solution:
    def isPrefixOfWord(self, sentence, searchWord):
        return next(
            (i for i, w in enumerate(sentence.split(), 1) if w.startswith(searchWord)),
            -1,
        )
```

时间为 O(n)，n 为句子长度，辅助空间为 O(n)。

## 边界与验证

前缀可以等于整个单词，找不到时返回负一。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串 · 字符串匹配

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
