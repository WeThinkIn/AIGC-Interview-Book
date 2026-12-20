# 2085. 统计出现过一次的公共字符串

[力扣中国站原题](https://leetcode.cn/problems/count-common-words-with-one-occurrence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

统计分别在两个数组中都恰好出现一次的字符串数量。

## 对照两个词频表筛选共同唯一项

独立建立两个数组的词频表，遍历第一个表的所有键，只保留其在两边的频次都为一的单词。

## 为什么成立

所有共同出现的单词都一定在第一张表中。每个键只遍历一次，两次频次检查正好排除缺失或重复的单词。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def countWords(self, words1, words2):
        a, b = Counter(words1), Counter(words2)
        return sum(v == 1 and b.get(x) == 1 for x, v in a.items())
```

时间为 O(L) 期望，L 为所有单词总长度，辅助空间为 O(u)，u 为不同单词数。

## 边界与验证

仅在合并后出现两次不一定符合条件，可能两次都来自同一侧。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
