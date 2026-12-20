# 399. 除法求值

[力扣中国站原题](https://leetcode.cn/problems/evaluate-division/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/evaluate-division/submissions/764047692/)已核对 29/29 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 99.37%。 [查看同语言对比](../../官方判题.md)

已知一批两变量之商，回答任意查询中的商，无法确定时返回负一。

## 用分量代表统一每个变量的相对取值

每个连通分量选一个代表变量，假设其值为一。根据已知比例沿图传播，把每个变量换算为相对代表的数值。

## 为什么成立

题目保证方程不矛盾。连通分量内所有相对值同时乘任意非零常数，商都不变，因而两个相对值直接相除就是答案。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def calcEquation(self, equations, values, queries):
        graph = defaultdict(list)
        for (a, b), x in zip(equations, values):
            graph[a].append((b, x))
            graph[b].append((a, 1 / x))
        group = {}
        ratio = {}
        for start in graph:
            if start in group:
                continue
            group[start] = start
            ratio[start] = 1.0
            todo = [start]
            for u in todo:
                for v, w in graph[u]:
                    if v not in group:
                        group[v] = start
                        ratio[v] = ratio[u] / w
                        todo.append(v)
        return [
            ratio[a] / ratio[b] if a in group and group[a] == group.get(b) else -1.0
            for a, b in queries
        ]
```

时间为 期望 O(V+E+Q)，辅助空间为 O(V+E)。

## 边界与验证

未出现过的变量即使与自己相除也无法确定。V 是变量数量，E 是已知方程数，Q 是查询数。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
