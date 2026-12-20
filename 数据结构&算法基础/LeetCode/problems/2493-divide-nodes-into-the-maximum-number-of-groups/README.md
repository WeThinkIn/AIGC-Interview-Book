# 2493. 将节点分成尽可能多的组

[力扣中国站原题](https://leetcode.cn/problems/divide-nodes-into-the-maximum-number-of-groups/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

把所有顶点分成尽量多的非空组，每条边连接的组号必须恰好相差一，无法做到时返回负一。

## 先判二分图，再累加各分量直径加一

先将每个连通分量二染色，失败则无解。再从分量内每个顶点分别广搜，选能产生最多层的起点，把各分量的最大层数相加。

## 为什么成立

合法组号的奇偶性必须给出二染色。任意两个点的组号差不超过它们的最短距离，故一个分量至多占直径加一组。二分图广搜中相邻顶点层差至多一且奇偶不同，只能相差一，选直径端点即可达到上界。

## Python 3 实现

```python
class Solution:
    def magnificentSets(self, n, edges):
        adj = [[] for _ in range(n)]
        for a, b in edges:
            adj[a - 1].append(b - 1)
            adj[b - 1].append(a - 1)
        color = [0] * n
        ans = 0
        for start in range(n):
            if color[start]:
                continue
            color[start] = 1
            comp = [start]
            for u in comp:
                for v in adj[u]:
                    if color[u] == color[v]:
                        return -1
                    if not color[v]:
                        color[v] = -color[u]
                        comp.append(v)
            width = 1
            for s in comp:
                dist = [0] * n
                dist[s] = 1
                queue = [s]
                for u in queue:
                    for v in adj[u]:
                        if not dist[v]:
                            dist[v] = dist[u] + 1
                            queue.append(v)
                width = max(width, dist[queue[-1]])
            ans += width
        return ans
```

时间为 O(n(n+m))，辅助空间为 O(n + m)。

## 边界与验证

不同分量可以占据互不重叠的连续编号区间。没有邻居的点单独贡献一组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
