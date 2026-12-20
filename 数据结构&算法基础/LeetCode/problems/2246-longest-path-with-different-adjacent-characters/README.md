# 2246. 相邻字符不同的最长路径

[力扣中国站原题](https://leetcode.cn/problems/longest-path-with-different-adjacent-characters/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

在带字符的树中，求每一对相邻节点字符都不同的最长简单路径所含的节点数。

## 从叶子向上合并不同字符的两条长链

记录每个节点还未处理的孩子数，从叶子开始上推。合法的子链先与父节点已有的最长链拼接更新答案，再尝试延长父节点的单链。

## 为什么成立

每条路径都有唯一的最高点，在这里可以分成至多两条来自不同孩子的向下链。处理第二条链时第一条已被计入父节点，先拼后更新保证不会重复使用同一孩子。

## Python 3 实现

```python
class Solution:
    def longestPath(self, parent, s):
        n = len(parent)
        degree = [0] * n
        for i in range(1, n):
            degree[parent[i]] += 1
        q = [i for i, c in enumerate(degree) if c == 0]
        length = [1] * n
        best = 1
        for x in q:
            p = parent[x]
            if p < 0:
                continue
            if s[p] != s[x]:
                best = max(best, length[p] + length[x])
                length[p] = max(length[p], length[x] + 1)
            degree[p] -= 1
            if degree[p] == 0:
                q.append(p)
        return best
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

字符相同的父子边无法连接，但子树自身的最优路径仍然有效。只有根时答案为一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
