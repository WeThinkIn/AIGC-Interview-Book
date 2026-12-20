# 127. 单词接龙

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/127/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 让较小的前沿先扩展

始点和终点各保留一层单词，每轮只扩展较小的一侧。新单词若在另一侧的当前层中，就得到两端的最短连接。已访问的词立即移出字典，避免重复扩展。若有 N 个不同单词、词长 L，对固定字母表最坏时间 O(NL²)，辅助空间 O(NL)。

该 Python 3 版本已通过 2 组公开样例和 85 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from string import ascii_lowercase


class Solution:
    def ladderLength(self, beginWord, endWord, wordList):
        words = set(wordList)
        if endWord not in words:
            return 0
        if beginWord == endWord:
            return 1
        left, right = {beginWord}, {endWord}
        words.discard(beginWord)
        words.discard(endWord)
        steps = 1
        while left and right:
            if len(left) > len(right):
                left, right = right, left
            following = set()
            for w in left:
                for i in range(len(w)):
                    a, b = w[:i], w[i + 1 :]
                    for c in ascii_lowercase:
                        candidate = a + c + b
                        if candidate in right:
                            return steps + 1
                        if candidate in words:
                            following.add(candidate)
                            words.remove(candidate)
            steps += 1
            left = following
        return 0
```
