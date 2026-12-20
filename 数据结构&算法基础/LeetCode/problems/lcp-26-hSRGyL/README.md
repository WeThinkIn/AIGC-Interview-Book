# LCP 26. 导航装置

[力扣中国站原题](https://leetcode.cn/problems/hSRGyL/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

在一棵树中选择尽量少的导航点，使所有节点到导航点的距离向量两两不同。

## 按叶子首先遇到的分叉点分组

把二叉树还原为无向邻接表。从每片叶子沿度为二的链向内走，找到首个度至少为三的分叉点。若有 k 条终端分支汇入这里，就在其中 k−1 条上各放一个装置。

## 为什么成立

同一分叉点若留下两条无装置的终端分支，两条分支的第一步对所有装置等距。反过来，每个通向其他分叉点的方向最终都含有已放置的装置，故任意分叉点最多一个方向无装置。两点若等距于所有装置，它们的路径中点就必须有两个方向都无装置，矛盾。

## Python 3 实现

```python
class Solution:
    def navigation(self, root) -> int:
        graph = {}
        stack = [root]
        while stack:
            node = stack.pop()
            graph.setdefault(node.val, [])
            for child in (node.left, node.right):
                if child is not None:
                    graph[node.val].append(child.val)
                    graph[child.val] = [node.val]
                    stack.append(child)
        ends = {}
        for leaf, neighbors in graph.items():
            if len(neighbors) != 1:
                continue
            previous, cur = leaf, neighbors[0]
            while len(graph[cur]) == 2:
                x, y = graph[cur]
                previous, cur = cur, y if x == previous else x
            if len(graph[cur]) == 1:
                return 1
            ends[cur] = ends.get(cur, 0) + 1
        return sum(count - 1 for count in ends.values())
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

若整棵树是一条链，只需在一端放一个。判断分叉用无向度数，根有两个孩子时无向度数也只有二。

本地通过 2 组公开输入和 240 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 动态规划 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
