# 1722. 执行交换操作后的最小汉明距离

[力扣中国站原题](https://leetcode.cn/problems/minimize-hamming-distance-after-swap-operations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

允许反复交换指定下标对，使两个数组中值不同的位置数最少。

## 按可交换的连通块匹配每种数值

用并查集合并每对下标。按连通块和数值统计原数组的库存，扫描目标数组时尝试在同一块内消耗一个匹配值。

## 为什么成立

一条路径上的连续交换再沿途回退可以只交换两端，因此同一块内的值可任意重排。每个值的匹配上限由两边频次的较小值决定，逐次匹配恰好达到这个上限。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minimumHammingDistance(self, source, target, allowedSwaps):
        n = len(source)
        parent = list(range(n))

        def find(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        size = [1] * n
        for i, j in allowedSwaps:
            u, v = find(i), find(j)
            if u != v:
                if size[u] < size[v]:
                    u, v = v, u
                parent[v] = u
                size[u] += size[v]
        pool = Counter((find(i), x) for i, x in enumerate(source))
        ans = 0
        for i, x in enumerate(target):
            key = (find(i), x)
            if pool[key]:
                pool[key] -= 1
            else:
                ans += 1
        return ans
```

时间为 O((n+m)α(n)) 期望，m 为交换对数，辅助空间为 O(n)。

## 边界与验证

重复值按份数匹配。没有交换边的下标也单独构成一块。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
