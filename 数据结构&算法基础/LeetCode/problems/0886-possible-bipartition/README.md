# 886. 可能的二分法

[力扣中国站原题](https://leetcode.cn/problems/possible-bipartition/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

判断能否把所有人分到两组，使每一对不能同组的人都在不同组。

## 对每个连通分量独立二染色

将约束看作无向边，在每个未访问的分量任选起点染色，沿边强制相邻点取相反颜色。

## 为什么成立

选定起点后，沿任意一条路径每走一步就必须换色。同色冲突表示两条路径要求不一致，交换整个分量的颜色也无法解决。无冲突时颜色本身就是合法分组。

## Python 3 实现

```python
class Solution:
    def possibleBipartition(self, n, dislikes):
        adj = [[] for _ in range(n + 1)]
        for a, b in dislikes:
            adj[a].append(b)
            adj[b].append(a)
        color = [0] * (n + 1)
        for i in range(1, n + 1):
            if color[i]:
                continue
            color[i] = 1
            todo = [i]
            while todo:
                u = todo.pop()
                for v in adj[u]:
                    if color[v] == color[u]:
                        return False
                    if not color[v]:
                        color[v] = -color[u]
                        todo.append(v)
        return True
```

时间为 O(n+E)，辅助空间为 O(n+E)。

## 边界与验证

图可能不连通，必须让每个未染色的点都有机会成为起点。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
