# 692. 前K个高频单词

[力扣中国站原题](https://leetcode.cn/problems/top-k-frequent-words/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/top-k-frequent-words/submissions/764153592/)已核对 113/113 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 67.72%。 [查看同语言对比](../../官方判题.md)

按频次降序输出前 k 个单词，频次相同时按字典序升序。

## 用大小为 k 的堆保留高频单词

把每个词的排序键设为负频次和单词本身，再用有界堆选择最小的 k 个键。

## 为什么成立

负号把频次越高转换为排序越靠前，同频项由第二关键字确定先后。频次表的每个键只出现一次，因而输出不会重复。

## Python 3 实现

```python
from collections import Counter
from heapq import nsmallest


class Solution:
    def topKFrequent(self, words, k):
        count = Counter(words)
        return nsmallest(k, count, key=lambda w: (-count[w], w))
```

时间为 O(n+d log(k+1)) 期望，d 为不同词数，词长有界，辅助空间为 O(d+k)。

## 边界与验证

并列时不能按输入顺序处理，必须使用单词本身作为第二关键字。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字典树 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
