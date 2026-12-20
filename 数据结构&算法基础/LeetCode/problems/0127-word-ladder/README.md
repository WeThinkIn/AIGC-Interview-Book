# 127. 单词接龙

[力扣中国站原题](https://leetcode.cn/problems/word-ladder/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/word-ladder/submissions/764037601/)已核对 57/57 个用例。运行时间 60 ms，击败 **84.70%**，内存 22.3 MB，击败 18.15%。 [查看同语言对比](../../官方判题.md)

每次改一个字母并使结果属于给定词表，求到达目标词所需最短序列的词数。

## 按单字符空位建立邻接桶，逐层寻找目标词

对词表中每个词轮流遮住一个字符，按所得模式分桶。从起点做广度优先搜索，读取一个桶后立刻删除。

## 为什么成立

相差一个字符的词必共享对应模式。首次访问这个桶时，全部未访问的邻居已经获得最小可能距离，之后再访问同桶无法缩短它。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def ladderLength(self, beginWord, endWord, wordList):
        words = set(wordList)
        if endWord not in words:
            return 0
        buckets = defaultdict(list)
        for w in words:
            for i in range(len(w)):
                buckets[w[:i] + "*" + w[i + 1 :]].append(w)
        q = [beginWord]
        seen = {beginWord}
        distance = 1
        while q:
            more = []
            for w in q:
                if w == endWord:
                    return distance
                for i in range(len(w)):
                    for z in buckets.pop(w[:i] + "*" + w[i + 1 :], ()):
                        if z not in seen:
                            seen.add(z)
                            more.append(z)
            q = more
            distance += 1
        return 0
```

时间为 期望 O(NL²)，辅助空间为 O(NL²)。

## 边界与验证

起点本身也计为一个词。N 是词表大小，L 为词长，模式字符串的复制与哈希都要计入成本。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

广度优先搜索 · 哈希表 · 字符串 · 双向搜索

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
