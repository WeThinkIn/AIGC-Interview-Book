# 847. 访问所有节点的最短路径

[力扣中国站原题](https://leetcode.cn/problems/shortest-path-visiting-all-nodes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

允许从任意节点出发并重复经过节点，求访问所有点的最短步数。

## 多源广搜节点与已访集合的组合状态

把当前位置和已访问点的位集共同作为状态。所有单点初始状态同时入队，每走过一条边就把新点加入位集。

## 为什么成立

具有相同终点和相同已访集合的两条路径，对后续任务完全等价。广搜先到达的那条最短，因此只需保留第一次遇到的状态。

## Python 3 实现

```python
from collections import deque


class Solution:
    def shortestPathLength(self, graph):
        n = len(graph)
        all_seen = (1 << n) - 1
        queue = deque((i, 1 << i, 0) for i in range(n))
        seen = [{1 << i} for i in range(n)]
        while queue:
            u, mask, dist = queue.popleft()
            if mask == all_seen:
                return dist
            for v in graph[u]:
                nxt = mask | (1 << v)
                if nxt not in seen[v]:
                    seen[v].add(nxt)
                    queue.append((v, nxt, dist + 1))
```

时间为 O((V+E)·2ⱽ)，辅助空间为 O(V·2ⱽ)。

## 边界与验证

重复经过旧节点可能是最短路的一部分，不能只按节点本身去重。单个节点的答案为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 广度优先搜索 · 图 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
