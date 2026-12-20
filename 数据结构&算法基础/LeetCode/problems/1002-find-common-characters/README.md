# 1002. 查找共用字符

[力扣中国站原题](https://leetcode.cn/problems/find-common-characters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

找出所有单词共同拥有的字符，每个字符可以按公共出现次数重复输出。

## 对字母计数取逐项最小值

用第一个单词的频次表初始化，逐个与后续单词取计数交集，最后按频次展开。

## 为什么成立

一个字母能在每个单词中各取走的最大次数正好是所有频次的最小值。不同字符的计数互不影响。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def commonChars(self, words):
        common = Counter(words[0])
        for i in range(1, len(words)):
            common &= Counter(words[i])
            if not common:
                break
        return list(common.elements())
```

时间为 O(S)，S 为总字符数，辅助空间为 O(Σ)，不含输出。

## 边界与验证

Σ 为字母表大小。交集为空后再加入新词也不会恢复，可立即停止。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
