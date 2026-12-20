# LCP 16. 游乐园的游览计划

[力扣中国站原题](https://leetcode.cn/problems/you-le-yuan-de-you-lan-ji-hua/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

选择两个含有同一中心点的三角形，最大化它们覆盖的不同顶点的权值和。

## 为每个重点项目保留至多七个备用三角形

按度数和编号给边定向，枚举每个三角形一次。固定中心后，其余两点组成一条候选边。先取最重边，分别禁掉它的一个端点再取最重边，最多禁两次，留下至多七条边。

## 为什么成立

任给首条边 E 和最优搭档 F，禁止 E 中没有出现在 F 的端点，至多两个。分支搜索每次若碰到禁点，必有一个子分支会排除它，所以候选集含有在该限制下的最重边。它与 E 重合的权值不会更多，合并后不会更差。度数定向使每点出度为 O(√m)。T 是三角形数。

## Python 3 实现

```python
class Solution:
    def maxWeight(self, edges: list[list[int]], value: list[int]) -> int:
        n = len(value)
        degree = [0] * n
        for a, b in edges:
            degree[a] += 1
            degree[b] += 1
        higher = [set() for _ in value]
        for a, b in edges:
            if (degree[a], a) > (degree[b], b):
                a, b = b, a
            higher[a].add(b)
        options = [[] for _ in value]
        for a, neighbors in enumerate(higher):
            for b in neighbors:
                for c in neighbors & higher[b]:
                    options[a].append((value[b] + value[c], b, c))
                    options[b].append((value[a] + value[c], a, c))
                    options[c].append((value[a] + value[b], a, b))
        answer = 0
        for main, pairs in enumerate(options):
            if not pairs:
                continue
            short = set()

            def select(ban):
                candidate = max(
                    (
                        edge
                        for edge in pairs
                        if edge[1] not in ban and edge[2] not in ban
                    ),
                    default=None,
                )
                if candidate is None:
                    return
                short.add(candidate)
                if len(ban) < 2:
                    select(ban | {candidate[1]})
                    select(ban | {candidate[2]})

            select(set())
            for total, u, v in pairs:
                for _, a, b in short:
                    score = total + value[main]
                    if a != u and a != v:
                        score += value[a]
                    if b != u and b != v:
                        score += value[b]
                    if score > answer:
                        answer = score
        return answer
```

时间为 期望 O(n + m√m)，辅助空间为 O(n + m + T)。

## 边界与验证

同一个项目多次经过只计一次。允许两次使用同一三角形，因此图中恰好只有一个三角形时也应计分。

本地通过 3 组公开输入和 1263 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 几何 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
