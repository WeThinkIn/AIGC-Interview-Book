# 1971. 寻找图中是否存在路径

[力扣中国站原题](https://leetcode.cn/problems/find-if-path-exists-in-graph/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

给定无向图，判断起点和终点之间是否存在路径。

## 合并无向边并比较两个端点的代表元

初始化每个节点单独成集合。遍历所有边，将两端所在集合按大小合并。查找时压缩路径，最后比较起点和终点的根。

## 为什么成立

一条边能把两侧的所有可达节点合并到一个连通块中，不会连接其他无关节点。按边依次合并后，集合划分正是整张图的连通分量。

## Python 3 实现

```python
class Solution:
    def validPath(self, n, edges, source, destination):
        if source == destination:
            return True
        parent = list(range(n))
        size = [1] * n

        def root(x):
            while x != parent[x]:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for x, y in edges:
            x, y = root(x), root(y)
            if x != y:
                if size[x] < size[y]:
                    x, y = y, x
                parent[y] = x
                size[x] += size[y]
        return root(source) == root(destination)
```

时间为 O(n+mα(n))，辅助空间为 O(n)。

## 边界与验证

起终点相同可沿零条边到达。孤立节点不会与其他节点误合并。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
