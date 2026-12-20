# 1627. 带阈值的图连通性

[力扣中国站原题](https://leetcode.cn/problems/graph-connectivity-with-threshold/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

城市编号有大于阈值的公共因子时可以直接通行，判断各对城市能否经若干次中转到达。

## 枚举超过阈值的公因数并合并倍数

按因数从阈值加一开始，依次把每个因数的倍数并到同一集合中。每个查询只比较代表元。

## 为什么成立

具有公共因数 d 的任意两城都能经 d 连通。反过来，每一次合并都因共享一个合法因数而成立，故并查集得到的恰是题设连通分量。

## Python 3 实现

```python
class Solution:
    def areConnected(self, n, threshold, queries):
        if threshold == 0:
            return [True] * len(queries)
        parent = [-1] * (n + 1)

        def find(x):
            while parent[x] >= 0:
                if parent[parent[x]] >= 0:
                    parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for d in range(threshold + 1, n // 2 + 1):
            for x in range(2 * d, n + 1, d):
                a, b = find(d), find(x)
                if a != b:
                    if parent[a] > parent[b]:
                        a, b = b, a
                    parent[a] += parent[b]
                    parent[b] = a
        return [find(x) == find(y) for x, y in queries]
```

时间为 O((n log n+q)·α(n))，辅助空间为 O(n)，不含输出。

## 边界与验证

阈值为零时一是所有编号的公共因数。超过 n 的一半后已不存在两个不同的正倍数。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 数组 · 数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
