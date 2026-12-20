# 126. 单词接龙 II

[力扣中国站原题](https://leetcode.cn/problems/word-ladder-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/word-ladder-ii/submissions/764037541/)已核对 38/38 个用例。运行时间 18 ms，击败 **78.95%**，内存 19.6 MB，击败 52.63%。 [查看同语言对比](../../官方判题.md)

每次改动一个字母并经过词典中的词，返回起点到终点的所有最短转换路径。

## 按层记录全部最短前驱

对 n 个长度为 L 的单词做广度优先搜索。整层处理完才从候选集合删去新词，并为新词记录这一层中所有可达的父节点。最后从终点往前枚举路径。

## 为什么成立

每个新词的父节点都在上一层，沿前驱边回溯每次都减少一步。首次到达终点的整层恰好收集了所有最短路径的末条边，递归套用便不重不漏。

## Python 3 实现

```python
from collections import defaultdict
from string import ascii_lowercase


class Solution:
    def findLadders(self, beginWord, endWord, wordList):
        remaining = set(wordList)
        if endWord not in remaining:
            return []
        remaining.discard(beginWord)
        parents = defaultdict(list)
        frontier = {beginWord}
        while frontier and endWord not in frontier:
            nxt = set()
            for word in frontier:
                for i in range(len(word)):
                    left, right = word[:i], word[i + 1 :]
                    for ch in ascii_lowercase:
                        other = left + ch + right
                        if other in remaining:
                            parents[other].append(word)
                            nxt.add(other)
            remaining.difference_update(nxt)
            frontier = nxt
        if not frontier:
            return []
        out, path = [], [endWord]

        def emit(word):
            if word == beginWord:
                out.append(path[::-1])
                return
            for prev in parents[word]:
                path.append(prev)
                emit(prev)
                path.pop()

        emit(endWord)
        return out
```

时间为 O(26nL² + P)，P 为输出中的单词总数，辅助空间为 O(nL + E)，E 为前驱边数。

## 边界与验证

发现终点时仍要完成本层。起点若出现在词典中需先移除，避免回到起点。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

广度优先搜索 · 哈希表 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
