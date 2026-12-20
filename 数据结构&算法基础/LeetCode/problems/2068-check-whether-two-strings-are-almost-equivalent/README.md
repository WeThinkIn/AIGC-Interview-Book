# 2068. 检查两个字符串是否几乎相等

[力扣中国站原题](https://leetcode.cn/problems/check-whether-two-strings-are-almost-equivalent/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

判断两个单词中每个字母出现次数的绝对差是否都不超过三。

## 用带符号频次差检查两串

对第一个串计数，再用第二串逐项相减，保留所有负数和零，最后检查差值范围。

## 为什么成立

每个键的结果正是两个单词对应频次相减。落在负三到三的闭区间与绝对差不超过三完全等价。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def checkAlmostEquivalent(self, word1, word2):
        d = Counter(word1)
        d.subtract(word2)
        return all(-3 <= v <= 3 for v in d.values())
```

时间为 O(n)，辅助空间为 O(Σ)，Σ 为字母表大小。

## 边界与验证

只在第二串出现的字母也要检查，直接使用会丢弃负值的计数器减法会漏掉它们。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
