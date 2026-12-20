# 1044. 最长重复子串

[力扣中国站原题](https://leetcode.cn/problems/longest-duplicate-substring/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

找出出现至少两次的最长连续子串，两次出现允许重叠。

## 用后缀自动机按结束位置统计重复子串

构造后缀自动机，给每次追加字符形成的前缀状态计一次出现，拆分出来的克隆状态不额外计数。将状态按最大串长分桶，从长到短沿后缀链接汇总出现次数。

## 为什么成立

自动机把结束位置集合相同的子串归在同一状态。一个前缀的每个后缀都会沿链接接收到该结束位置的计数。按长度递减处理时，首个计数至少为二的状态就对应全局最长重复串。

## Python 3 实现

```python
class Solution:
    def longestDupSubstring(self, s):
        edges = [{}]
        link = [-1]
        length = [0]
        end = [-1]
        count = [0]
        last = 0
        for i, c in enumerate(s):
            cur = len(edges)
            edges.append({})
            length.append(length[last] + 1)
            link.append(0)
            end.append(i)
            count.append(1)
            p = last
            while p >= 0 and c not in edges[p]:
                edges[p][c] = cur
                p = link[p]
            if p >= 0:
                q = edges[p][c]
                if length[q] == length[p] + 1:
                    link[cur] = q
                else:
                    clone = len(edges)
                    edges.append(edges[q].copy())
                    length.append(length[p] + 1)
                    link.append(link[q])
                    count.append(0)
                    end.append(end[q])
                    while p >= 0 and edges[p].get(c) == q:
                        edges[p][c] = clone
                        p = link[p]
                    link[cur] = link[q] = clone
            last = cur
        buckets = [[] for _ in range(len(s) + 1)]
        for i, v in enumerate(length):
            buckets[v].append(i)
        for k in range(len(s), 0, -1):
            for u in buckets[k]:
                if count[u] > 1:
                    return s[end[u] + 1 - k : end[u] + 1]
                count[link[u]] += count[u]
        return ""
```

时间为 固定字母表下期望 O(n)，辅助空间为 O(n)。

## 边界与验证

另存每个状态的一处结束位置以还原子串。相同字符连续出现也能计入重叠答案，无重复时返回空串。

本地通过 2 组公开输入和 78 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 二分查找 · 后缀数组 · Suffix Tree

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
