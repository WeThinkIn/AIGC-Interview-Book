# 1042. 不邻接植花

[力扣中国站原题](https://leetcode.cn/problems/flower-planting-with-no-adjacent/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

用四种花给所有花园着色，使每条相邻路径的两端颜色不同。

## 利用最大度数三逐点贪心着色

建立无向邻接表，依次为各花园选择一种没有被已处理邻居用过的颜色。

## 为什么成立

任意花园至多三个邻居，最多禁用三种颜色。无论先前如何选择，总能再选一种。每条边在较晚的端点着色时得到检查。

## Python 3 实现

```python
class Solution:
    def gardenNoAdj(self, n, paths):
        adj = [[] for _ in range(n)]
        for a, b in paths:
            adj[a - 1].append(b - 1)
            adj[b - 1].append(a - 1)
        colors = [0] * n
        for i, others in enumerate(adj):
            used = {colors[j] for j in others}
            colors[i] = next(x for x in (1, 2, 3, 4) if x not in used)
        return colors
```

时间为 O(n+m)，辅助空间为 O(n+m)。

## 边界与验证

输入编号从一开始，输出数组从零开始。未着色用零标记，与四种合法颜色区分。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 图的着色

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
