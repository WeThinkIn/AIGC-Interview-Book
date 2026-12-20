# 1697. 检查边长度限制的路径是否存在

[力扣中国站原题](https://leetcode.cn/problems/checking-existence-of-edge-length-limited-paths/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

对每个查询判断是否有路径让所有边长都严格小于查询上限。

## 按查询上限离线增量合并道路

按边长排序，并按限制值递增处理查询。用单调指针把所有新符合要求的边加入并查集，再按原始编号写入连通性答案。

## 为什么成立

处理某次查询时，并查集恰好包含所有严格短于其上限的边。允许的路径与这个子图里的连通性完全等价。限制增大后之前的边仍可保留。

## Python 3 实现

```python
class Solution:
    def distanceLimitedPathsExist(self, n, edgeList, queries):
        parent = [-1] * n

        def find(x):
            while parent[x] >= 0:
                if parent[parent[x]] >= 0:
                    parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        edgeList.sort(key=lambda e: e[2])
        ans = [False] * len(queries)
        j = 0
        for i in sorted(range(len(queries)), key=lambda i: queries[i][2]):
            a, b, limit = queries[i]
            while j < len(edgeList) and edgeList[j][2] < limit:
                x, y, _ = edgeList[j]
                x, y = find(x), find(y)
                if x != y:
                    if parent[x] > parent[y]:
                        x, y = y, x
                    parent[x] += parent[y]
                    parent[y] = x
                j += 1
            ans[i] = find(a) == find(b)
        return ans
```

时间为 O(n+E log E+Q log Q+(E+Q)·α(n))，辅助空间为 O(n+E+Q)，含排序空间。

## 边界与验证

等于上限的边不能提前加入。同一对点之间可以有多条边，重复合并不影响结果。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 图 · 数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
