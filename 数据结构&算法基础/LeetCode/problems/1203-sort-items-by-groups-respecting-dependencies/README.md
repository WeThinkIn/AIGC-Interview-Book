# 1203. 项目管理

[力扣中国站原题](https://leetcode.cn/problems/sort-items-by-groups-respecting-dependencies/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

给项目安排顺序，同组项目必须连续，所有先决项目均要排在对应项目之前。

## 分别排序组间依赖和组内依赖

每个未分组的项目独立成组。跨组依赖只连组图，同组依赖只连项目图。分别做拓扑排序，再按组序依次输出各组内部排好的项目。

## 为什么成立

同组必须连续，所以跨组依赖要求对应组整体有序。组内排序不会改变组间先后。两张图任一含环即不可能满足要求，否则拼接结果满足全部边。

## Python 3 实现

```python
from collections import defaultdict, deque


class Solution:
    def sortItems(self, n, m, group, beforeItems):
        owner = group[:]
        for i, g in enumerate(owner):
            if g < 0:
                owner[i] = m
                m += 1
        groups = [[] for _ in range(m)]
        items = [[] for _ in range(n)]
        gd = [0] * m
        ind = [0] * n
        for v, sources in enumerate(beforeItems):
            for u in sources:
                if owner[u] == owner[v]:
                    items[u].append(v)
                    ind[v] += 1
                else:
                    groups[owner[u]].append(owner[v])
                    gd[owner[v]] += 1

        def topo(edges, degree):
            ready = deque(i for i, d in enumerate(degree) if d == 0)
            order = []
            while ready:
                u = ready.popleft()
                order.append(u)
                for v in edges[u]:
                    degree[v] -= 1
                    if degree[v] == 0:
                        ready.append(v)
            return order

        gorder = topo(groups, gd)
        iorder = topo(items, ind)
        if len(gorder) != m or len(iorder) != n:
            return []
        by_group = defaultdict(list)
        for i in iorder:
            by_group[owner[i]].append(i)
        return [v for g in gorder for v in by_group[g]]
```

时间为 O(m+n+E)，辅助空间为 O(m+n+E)。

## 边界与验证

多个项目依赖可能产生相同的组边。这里保留所有边，同时按同样次数增加和减少入度。E 是依赖总数。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
