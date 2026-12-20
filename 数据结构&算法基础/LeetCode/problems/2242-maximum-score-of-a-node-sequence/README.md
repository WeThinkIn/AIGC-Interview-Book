# 2242. 节点序列的最大得分

[力扣中国站原题](https://leetcode.cn/problems/maximum-score-of-a-node-sequence/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

在无向图中找四个不同顶点依次连接的简单路径，求最大点权和。

## 枚举中间边并保留每个点得分最高的三个邻居

遍历边时给每个顶点维护分数最高的三个邻居。再把每条边当作中间边，从两端的候选中各取一个不同的外侧顶点。

## 为什么成立

给定中间边以及另一端的外侧顶点后，当前端最多要排除两个邻居。前三名中必有可行的最高分候选。依次这样替换两个外侧点，最优分数不会降低。

## Python 3 实现

```python
from heapq import heappush, heapreplace


class Solution:
    def maximumScore(self, scores, edges):
        top = [[] for _ in scores]
        for u, v in edges:
            for x, y in ((u, v), (v, u)):
                heap = top[x]
                if len(heap) < 3:
                    heappush(heap, (scores[y], y))
                elif scores[y] > heap[0][0]:
                    heapreplace(heap, (scores[y], y))
        best = -1
        for u, v in edges:
            base = scores[u] + scores[v]
            for x, a in top[u]:
                if a == v:
                    continue
                for y, b in top[v]:
                    if b != u and b != a:
                        best = max(best, base + x + y)
        return best
```

时间为 O(n + m)，辅助空间为 O(n)。

## 边界与验证

邻居不够三个时全部保留。同分可以任选三个，若找不到四个互异顶点则返回负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 数组 · 枚举 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
