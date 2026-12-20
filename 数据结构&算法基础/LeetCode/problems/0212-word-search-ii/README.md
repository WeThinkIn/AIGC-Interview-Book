# 212. 单词搜索 II

[力扣中国站原题](https://leetcode.cn/problems/word-search-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/word-search-ii/submissions/764039756/)已核对 65/65 个用例。运行时间 390 ms，击败 **98.02%**，内存 20.4 MB，击败 97.58%。 [查看同语言对比](../../官方判题.md)

从字母网格中找出能按相邻格连成的所有目标单词，一条路径不能重复使用格子。

## 用前缀树共享搜索路径，找到单词后删除空分支

先排除字母数量不足的单词，再建前缀树。只沿树中存在的下一字符扩展，临时标记当前格。到达词尾就收集并删除结束标记，递归返回时删掉已无目标的分支。

## 为什么成立

任何可行单词的每个前缀都在树中，除非该前缀下的全部目标都已找到。删除空分支不会漏掉未发现的单词。L 是全部词长之和，D 是最长单词长度。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findWords(self, board, words):
        h, w = len(board), len(board[0])
        available = Counter(ch for row in board for ch in row)
        root = {}
        for word in words:
            if Counter(word) - available:
                continue
            node = root
            for ch in word:
                node = node.setdefault(ch, {})
            node[None] = word
        out = []

        def walk(i, j, parent):
            ch = board[i][j]
            node = parent.get(ch)
            if node is None:
                return
            word = node.pop(None, None)
            if word is not None:
                out.append(word)
            if node:
                board[i][j] = "#"
                if i:
                    walk(i - 1, j, node)
                if j:
                    walk(i, j - 1, node)
                if i + 1 < h:
                    walk(i + 1, j, node)
                if j + 1 < w:
                    walk(i, j + 1, node)
                board[i][j] = ch
            if not node:
                del parent[ch]

        for i in range(h):
            for j in range(w):
                if board[i][j] in root:
                    walk(i, j, root)
        return out
```

时间为 O(L+hw·3ᴰ) 上界，辅助空间为 O(L+D)。

## 边界与验证

一个词也可能是更长单词的前缀。命中后只移除词尾标记，仍需继续匹配更长的词。

本地通过 2 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字典树 · 数组 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
