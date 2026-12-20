# 884. 两句话中的不常见单词

[力扣中国站原题](https://leetcode.cn/problems/uncommon-words-from-two-sentences/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

找仅在一个句子中出现一次且另一个句子完全不含的词。

## 合并两句的词频后找只出现一次的词

先统计第一句的各词次数，再把第二句词频加入同一张表，取最终频次为一的所有单词。

## 为什么成立

两个句子的出现次数都是非负整数，两者之和为一恰好只可能是一次和零次的两种排列。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def uncommonFromSentences(self, s1, s2):
        freq = Counter(s1.split())
        freq.update(s2.split())
        return [s for s, c in freq.items() if c == 1]
```

时间为 O(L) 期望，L 为输入总长度，辅助空间为 O(L)。

## 边界与验证

若同一词在某一句内部重复出现，即使另一句不含它也不能选择。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
