# 802. 找到最终的安全状态

[力扣中国站原题](https://leetcode.cn/problems/find-eventual-safe-states/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

找出图中沿任一路径最终都会停在终点的节点。

## 从终点反向消去已确认的出边

建立反向邻接表，维护各点尚未确认可终止的出边数。从原出度为零的点开始，把已确认的点对前驱的影响逐个减掉。

## 为什么成立

终点必定符合条件。若一个点所有后继都符合，它也必然符合。过程结束时剩余的每个点都有剩余后继，沿这些边在有限图上必能进入环。

## Python 3 实现

```python
class Solution:
    def eventualSafeNodes(self, graph):
        parents = [[] for _ in graph]
        degree = [len(row) for row in graph]
        for u, row in enumerate(graph):
            for v in row:
                parents[v].append(u)
        queue = [i for i, d in enumerate(degree) if not d]
        for v in queue:
            for u in parents[v]:
                degree[u] -= 1
                if degree[u] == 0:
                    queue.append(u)
        return [i for i, d in enumerate(degree) if not d]
```

时间为 O(V+E)，辅助空间为 O(V+E)。

## 边界与验证

自环会保留一条未消去的出边。按下标扫描剩余出度，自然得到有序答案。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
