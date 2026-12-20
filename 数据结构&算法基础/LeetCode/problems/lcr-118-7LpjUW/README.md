# LCR 118. 冗余连接

[力扣中国站原题](https://leetcode.cn/problems/7LpjUW/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

一棵树加入一条额外的边，找出可删去并恢复成树的最后一条边。

## 按输入顺序检查哪条边第一次闭合一个环

逐条处理无向边。两端原来不连通就合并分量，已经相连时当前边闭合一个环，返回它。

## 为什么成立

原图只比树多一条边，故全图恰有一个简单环。环上最后读入的边首先发现两端已经连通，且是可删除边中顺序最靠后的一条。

## Python 3 实现

```python
class Solution:
    def findRedundantConnection(self, edges):
        parent = list(range(len(edges) + 1))
        size = [1] * len(parent)

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in edges:
            x, y = root(a), root(b)
            if x == y:
                return [a, b]
            if size[x] < size[y]:
                x, y = y, x
            parent[y] = x
            size[x] += size[y]
```

时间为 O(n·α(n))，辅助空间为 O(n)。

## 边界与验证

按集合大小合并并压缩路径。节点从一开始编号，并查集要多分配一个位置。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
