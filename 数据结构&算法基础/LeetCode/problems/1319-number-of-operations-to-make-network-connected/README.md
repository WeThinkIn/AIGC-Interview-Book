# 1319. 连通网络的操作次数

[力扣中国站原题](https://leetcode.cn/problems/number-of-operations-to-make-network-connected/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

允许改接现有网线，求让所有计算机连通的最少操作次数。

## 并查集统计需要连接的分量

先检查边数至少为 n−1，再用按大小合并的并查集计算连通分量数。

## 为什么成立

若有 c 个分量，生成森林只需 n−c 条边，剩余至少 c−1 条可以改接。每次至多合并两个分量，故最少也需要 c−1 次。

## Python 3 实现

```python
class Solution:
    def makeConnected(self, n, connections):
        if len(connections) < n - 1:
            return -1
        p = [-1] * n

        def find(i):
            while p[i] >= 0:
                if p[p[i]] >= 0:
                    p[i] = p[p[i]]
                i = p[i]
            return i

        parts = n
        for u, v in connections:
            a, b = find(u), find(v)
            if a == b:
                continue
            if p[a] > p[b]:
                a, b = b, a
            p[a] += p[b]
            p[b] = a
            parts -= 1
            if parts == 1:
                return 0
        return parts - 1
```

时间为 O(n+e·α(n))，辅助空间为 O(n)。

## 边界与验证

仅检查边数无法判定已经连通。若所有顶点提前合并完，可以立即返回零。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
