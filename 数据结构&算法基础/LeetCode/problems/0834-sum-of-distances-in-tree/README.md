# 834. 树中距离之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-distances-in-tree/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

求无权树中每个节点到其他所有节点的距离之和。

## 先统计子树大小，再沿边换根

先以零为根记录父节点和遍历顺序，逆序累加子树大小。每条边对零号根的距离和贡献为它下面的节点数。最后正序计算每次把根移向孩子后的答案。

## 为什么成立

从父亲换根到子节点 v 后，其子树的 size[v] 个节点都近一格，其他 n−size[v] 个节点都远一格，距离总和因此增加 n−2size[v]。每条边只需做一次转换。

## Python 3 实现

```python
class Solution:
    def sumOfDistancesInTree(self, n, edges):
        adj = [[] for _ in range(n)]
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
        order = [0]
        parent = [-1] * n
        for u in order:
            for v in adj[u]:
                if v != parent[u]:
                    parent[v] = u
                    order.append(v)
        size = [1] * n
        ans = [0] * n
        for i in range(n - 1, 0, -1):
            v = order[i]
            size[parent[v]] += size[v]
            ans[0] += size[v]
        for i in range(1, n):
            v = order[i]
            ans[v] = ans[parent[v]] + n - 2 * size[v]
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

单节点树返回零。使用显式访问顺序可以避免长链递归溢出。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 图 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
