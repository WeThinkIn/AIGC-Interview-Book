# LCR 114. 火星词典

[力扣中国站原题](https://leetcode.cn/problems/Jf1JuT/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

根据已经排序的词表推断一种可能的字母顺序，无解返回空字符串。

## 从相邻词的首个不同字母推导拓扑顺序

只在两个相邻词的首个不同字母间连有向边。若较长词出现在自身真前缀之前立即判无解。最后对所有出现过的字母进行拓扑排序。

## 为什么成立

每项字典序约束都由首个差异或前缀关系决定。所有相邻词条件同时满足后，整个词表有序，拓扑排序产生的正是相容的字母表。

## Python 3 实现

```python
class Solution:
    def alienOrder(self, words):
        graph = {c: set() for word in words for c in word}
        degree = dict.fromkeys(graph, 0)
        for a, b in zip(words, words[1:]):
            for x, y in zip(a, b):
                if x != y:
                    if y not in graph[x]:
                        graph[x].add(y)
                        degree[y] += 1
                    break
            else:
                if len(a) > len(b):
                    return ""
        order = [c for c, d in degree.items() if d == 0]
        for c in order:
            for v in graph[c]:
                degree[v] -= 1
                if degree[v] == 0:
                    order.append(v)
        return "".join(order) if len(order) == len(graph) else ""
```

时间为 期望 O(S+V+E)，辅助空间为 O(V+E+n)。

## 边界与验证

重复边只记一次入度。S 是总字符数，V 是不同字母数，E 是不同约束数，n 是词数。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
