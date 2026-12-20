# 785. 判断二分图

[力扣中国站原题](https://leetcode.cn/problems/is-graph-bipartite/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

判断无向图中的点能否分成两组，使每条边都连接不同组。

## 在每个连通分量内传播两种相反颜色

从每个未染色的点开始遍历，规定相邻点颜色相反，遇到同色相邻就停止。

## 为什么成立

一个连通分量选定起始颜色后，所有相邻的颜色要求都由路径决定。发生冲突意味着不存在满足这些条件的两组划分。

## Python 3 实现

```python
class Solution:
    def isBipartite(self, graph):
        color = [0] * len(graph)
        for i, c in enumerate(color):
            if c:
                continue
            color[i] = 1
            stack = [i]
            while stack:
                u = stack.pop()
                for v in graph[u]:
                    if color[v] == color[u]:
                        return False
                    if not color[v]:
                        color[v] = -color[u]
                        stack.append(v)
        return True
```

时间为 O(V+E)，辅助空间为 O(V)。

## 边界与验证

图可能不连通，孤立点也应标记已访问。V 为顶点数，E 为边数。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
