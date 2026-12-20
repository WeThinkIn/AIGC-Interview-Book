# 1129. 颜色交替的最短路径

[力扣中国站原题](https://leetcode.cn/problems/shortest-path-with-alternating-colors/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

从零号节点出发，沿红蓝颜色交替的有向边走到各点，返回各点最短距离。

## 把下一条边的颜色加入广度优先状态

每个节点拆成下一步应走红边或蓝边两个状态，起点允许两种选择。沿匹配颜色的边前进，并在到达新节点后切换颜色。

## 为什么成立

原图中每条颜色交替路径都对应状态图中的等长路径，反之亦然。等权图广度优先搜索能找到每个状态的最短距离。

## Python 3 实现

```python
class Solution:
    def shortestAlternatingPaths(self, n, redEdges, blueEdges):
        adj = [[[] for _ in range(n)] for _ in range(2)]
        for c, edges in enumerate((redEdges, blueEdges)):
            for a, b in edges:
                adj[c][a].append(b)
        dist = [[-1] * n for _ in range(2)]
        dist[0][0] = dist[1][0] = 0
        q = [(0, 0), (0, 1)]
        for u, c in q:
            for v in adj[c][u]:
                if dist[1 - c][v] < 0:
                    dist[1 - c][v] = dist[c][u] + 1
                    q.append((v, 1 - c))
        return [max(a, b) if min(a, b) < 0 else min(a, b) for a, b in zip(*dist)]
```

时间为 O(n+m)，辅助空间为 O(n+m)。

## 边界与验证

两种状态都不可达才返回负一。自环可能改变下一步可用颜色，不能只按节点去重。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
