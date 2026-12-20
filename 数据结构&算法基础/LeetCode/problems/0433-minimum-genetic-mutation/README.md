# 433. 最小基因变化

[力扣中国站原题](https://leetcode.cn/problems/minimum-genetic-mutation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/minimum-genetic-mutation/submissions/764049247/)已核对 20/20 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 44.12%。 [查看同语言对比](../../官方判题.md)

每一步只允许改变字符串的一个位置，且新串必须在候选集合内，求到达目标的最少步数。

## 在限定字符串集合里逐层查找最短路

按距离分层搜索。队列弹出一个串后枚举每个位置的其余字符，若得到的串还在未访问集合中就移除并入队。

## 为什么成立

所有合法变化都对应图中一条等权边。广度优先搜索保证首次访问节点时的步数最少，首次命中目标即可返回。

## Python 3 实现

```python
from collections import deque


class Solution:
    def minMutation(self, startGene, endGene, bank):
        if startGene == endGene:
            return 0
        remaining = set(bank)
        if endGene not in remaining:
            return -1
        remaining.discard(startGene)
        queue = deque([(startGene, 0)])
        while queue:
            word, dist = queue.popleft()
            for i in range(len(word)):
                prefix, suffix = word[:i], word[i + 1 :]
                for c in "ACGT":
                    if c == word[i]:
                        continue
                    other = prefix + c + suffix
                    if other == endGene:
                        return dist + 1
                    if other in remaining:
                        remaining.remove(other)
                        queue.append((other, dist + 1))
        return -1
```

时间为 O(nL²)，L 为字符串长度，n 为候选数加一，辅助空间为 O(nL)。

## 边界与验证

起点可以不在候选表中。若两串相同返回零，否则终点未列入候选表时不可达。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

广度优先搜索 · 哈希表 · 字符串 · 双向搜索

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
