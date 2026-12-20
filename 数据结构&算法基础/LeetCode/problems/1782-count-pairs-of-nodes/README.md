# 1782. 统计点对的数目

[力扣中国站原题](https://leetcode.cn/problems/count-pairs-of-nodes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

对每个阈值，统计与两端中至少一点相连的边数严格超过它的无序点对数，允许重边。

## 按度数频次统计点对并一次校正重边

先按度数分组，枚举各组组合统计度数和的分布。再对每个直接相连的点对，把一份计数从度数和移到减去重边条数的位置。最后求后缀和回答查询。

## 为什么成立

度数和仅把两点间的边多算了一次，按点对校正即可还原实际边数。若有 d 种不同正度数，总度数至少为 d(d+1)/2 且等于 2m，所以枚举度数组合也只需 O(m) 次。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def countPairs(self, n, edges, queries):
        deg = [0] * n
        shared = Counter()
        for u, v in edges:
            u -= 1
            v -= 1
            deg[u] += 1
            deg[v] += 1
            if u > v:
                u, v = v, u
            shared[u, v] += 1
        freq = list(Counter(deg).items())
        counts = [0] * (2 * len(edges) + 2)
        for i, (a, x) in enumerate(freq):
            counts[2 * a] += x * (x - 1) // 2
            for j in range(i):
                b, y = freq[j]
                counts[a + b] += x * y
        for (u, v), c in shared.items():
            s = deg[u] + deg[v]
            counts[s] -= 1
            counts[s - c] += 1
        for i in range(len(counts) - 2, -1, -1):
            counts[i] += counts[i + 1]
        return [counts[q + 1] for q in queries]
```

时间为 O(n+m+q) 期望，m 为边数，辅助空间为 O(n+m)。

## 边界与验证

相同度数组内使用组合数。每个直接相连的点对只移动一份，移动的距离才是重边数。严格大于 q 要从 q+1 处取后缀和。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 数组 · 哈希表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
