# 126. 单词接龙 II

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/126/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用通配位置建立邻接桶并保留同层父节点

将每一位依次替换成星号。同一桶中不同的单词恰好差一个字母。按层搜索时，先收集整层中访问这个桶的所有父节点，再从桶中扩展到下一层，这样清空桶也不会漏掉并列最短路径。最后沿父边回溯。设词数 N、词长 L、保留的边数 E、全部路径总长度 P，时间与空间均为 O(NL²+E+P)，含字符串切片和输出。

该 Python 3 版本已通过 2 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from collections import defaultdict


class Solution:
    def findLadders(self, beginWord, endWord, wordList):
        words = set(wordList)
        if endWord not in words:
            return []
        words.discard(beginWord)

        def patterns(word):
            for i in range(len(word)):
                yield word[:i] + "*" + word[i + 1 :]

        buckets = defaultdict(list)
        for word in words:
            for k in patterns(word):
                buckets[k].append(word)
        front = {beginWord}
        parents = defaultdict(list)
        while front and endWord not in front:
            requests = defaultdict(list)
            for u in front:
                for k in patterns(u):
                    if k in buckets:
                        requests[k].append(u)
            following = set()
            for k, prev in requests.items():
                for v in buckets.pop(k):
                    if v in words:
                        following.add(v)
                        parents[v].extend(prev)
            words -= following
            front = following
        if not front:
            return []
        out = []
        path = [endWord]
        work = [iter(parents[endWord])]
        while work:
            u = next(work[-1], None)
            if u is None:
                work.pop()
                path.pop()
            elif u == beginWord:
                out.append([beginWord] + path[::-1])
            else:
                path.append(u)
                work.append(iter(parents[u]))
        return out
```
