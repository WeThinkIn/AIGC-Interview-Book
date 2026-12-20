# 1192. 查找集群内的关键连接

[力扣中国站原题](https://leetcode.cn/problems/critical-connections-in-a-network/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

给定连通无向图，找出删除后会使图不连通的所有边。

## 用显式深度优先栈计算桥

为每个节点记录访问时间与其子树通过返祖边能够到达的最早访问时间。显式栈保留下一条待处理邻边的位置，在子树处理完毕时把最早时间传回父亲。

## 为什么成立

若子树最早可达时间严格晚于父节点的进入时间，那么除了父子树边，子树没有回到父节点或祖先的通路，删除该边会断开。否则存在绕行路径。

## Python 3 实现

```python
class Solution:
    def criticalConnections(self, n, connections):
        graph = [[] for _ in range(n)]
        for a, b in connections:
            graph[a].append(b)
            graph[b].append(a)
        time = [-1] * n
        low = [0] * n
        parent = [-1] * n
        pos = [0] * n
        stack = [0]
        time[0] = 0
        clock = 0
        ans = []
        while stack:
            u = stack[-1]
            if pos[u] == len(graph[u]):
                stack.pop()
                p = parent[u]
                if p >= 0:
                    if low[u] > time[p]:
                        ans.append([p, u])
                    if low[u] < low[p]:
                        low[p] = low[u]
                continue
            v = graph[u][pos[u]]
            pos[u] += 1
            if v == parent[u]:
                continue
            if time[v] < 0:
                clock += 1
                time[v] = low[v] = clock
                parent[v] = u
                stack.append(v)
            elif time[v] < low[u]:
                low[u] = time[v]
        return ans
```

时间为 O(n+m)，辅助空间为 O(n+m)。

## 边界与验证

图连通且无重复边，可直接跳过父节点方向。链长可达十万，使用迭代避免递归栈溢出。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 图 · 桥 · 双连通分量

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
