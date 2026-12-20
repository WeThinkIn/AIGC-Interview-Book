# 2114. 句子中的最多单词数

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-words-found-in-sentences/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

给定多个规范分词的句子，求单个句子包含的最多单词数。

## 以空格数量计算单词数

统计每个句子的空格数量，取其中最大值后加一。

## 为什么成立

每个句子至少有一个单词，相邻单词间恰有一个空格且首尾无空格。所以有 k 个单词时恰有 k−1 个空格。

## Python 3 实现

```python
class Solution:
    def mostWordsFound(self, sentences):
        return 1 + max(s.count(" ") for s in sentences)
```

时间为 O(L)，L 为总字符数，辅助空间为 O(1)。

## 边界与验证

只有一个单词时空格计数为零，也应返回一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
