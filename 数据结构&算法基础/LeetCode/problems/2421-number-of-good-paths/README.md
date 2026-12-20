# 2421. 好路径的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-good-paths/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

统计树中两端点数值相同、沿途没有更大节点的无向路径，单点也算路径。

## 按边两端的最大值递增合并树上分量

将每条边按两端点权的较大者排序，用并查集维护每个分量的最大值和该值的出现次数。两分量最大值相同时，把两个计数的乘积加入答案。

## 为什么成立

处理权值为 v 的边时，两侧已连接路径都不经过比 v 更大的节点。跨过当前边的新路径至少包含一个值为 v 的端侧节点，因此只有两端值同为 v 的组合合法。树上路径唯一，每对点只在首次连通时计数。

## Python 3 实现

```python
class Solution:
    def numberOfGoodPaths(self, vals, edges):
        n = len(vals)
        parent = list(range(n))
        size = [1] * n
        peak = vals[:]
        count = [1] * n

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ans = n
        for i, j in sorted(edges, key=lambda e: max(vals[e[0]], vals[e[1]])):
            x, y = find(i), find(j)
            if size[x] < size[y]:
                x, y = y, x
            parent[y] = x
            size[x] += size[y]
            if peak[x] == peak[y]:
                ans += count[x] * count[y]
                count[x] += count[y]
            elif peak[x] < peak[y]:
                peak[x] = peak[y]
                count[x] = count[y]
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

单点路径先计 n 条。合并时即使交换了并查集根，也要保留较大点权对应的计数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 并查集 · 图 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
