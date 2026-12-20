# 1579. 保证图可完全遍历

[力扣中国站原题](https://leetcode.cn/problems/remove-max-number-of-edges-to-keep-graph-fully-traversable/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

图中道路可能供一人或两人使用，求两人各自仍能遍历全图时最多能删去多少道路。

## 先构造共享生成森林，再补齐各自专用边

先用两人共用的边构造最大森林。复制并查集后分别加入各自允许的专用边，只保留合并不同分量的边。

## 为什么成立

每个人都需要一棵生成树。两树的公共部分一定是共用边组成的森林，其边数不超过先构造的最大森林。若图分别可连通，该森林可分别扩展成生成树，因而公共边最大、总保留数最小。

## Python 3 实现

```python
class Solution:
    def maxNumEdgesToRemove(self, n, edges):
        def find(p, x):
            while p[x] >= 0:
                if p[p[x]] >= 0:
                    p[x] = p[p[x]]
                x = p[x]
            return x

        def join(p, x, y):
            a, b = find(p, x), find(p, y)
            if a == b:
                return 0
            if p[a] > p[b]:
                a, b = b, a
            p[a] += p[b]
            p[b] = a
            return 1

        a = [-1] * (n + 1)
        shared = sum(join(a, x, y) for t, x, y in edges if t == 3)
        b = a.copy()
        ac = sum(join(a, x, y) for t, x, y in edges if t == 1)
        bc = sum(join(b, x, y) for t, x, y in edges if t == 2)
        if shared + ac != n - 1 or shared + bc != n - 1:
            return -1
        return len(edges) - shared - ac - bc
```

时间为 O(n+e·α(n))，辅助空间为 O(n)。

## 边界与验证

两个人的连通性必须分别检查，任一无法连通都返回负一。共用边在保留总数中只计一次。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
