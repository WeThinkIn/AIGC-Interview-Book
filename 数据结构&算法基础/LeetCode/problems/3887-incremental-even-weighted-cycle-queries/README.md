# 3887. 增量偶权环查询

[力扣中国站原题](https://leetcode.cn/problems/incremental-even-weighted-cycle-queries/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3801-3900.md)

按顺序尝试加入零一权无向边，只接受使图中每个环的边权和仍为偶数的边，统计接受总数。

## 用带奇偶关系的并查集判断新边是否冲突

为每个点记录它到并查集父节点的路径奇偶性，路径压缩时同步异或更新。不同分量可以直接连接，并根据新边推导两个根之间的奇偶性。

## 为什么成立

所有环均为偶权等价于同一分量两点间的任意路径都有相同的奇偶性。若两个端点已连接，新边只有与已有路径奇偶性一致才不会形成奇权环。

## Python 3 实现

```python
class Solution:
    def numberOfEdgesAdded(self, n, edges):
        parent = list(range(n))
        size = [1] * n
        parity = [0] * n

        def find(x):
            if parent[x] != x:
                p = parent[x]
                parent[x] = find(p)
                parity[x] ^= parity[p]
            return parent[x]

        kept = 0
        for a, b, w in edges:
            x, y = find(a), find(b)
            required = parity[a] ^ parity[b] ^ w
            if x == y:
                kept += required == 0
                continue
            if size[x] < size[y]:
                x, y = y, x
            parent[y] = x
            parity[y] = required
            size[x] += size[y]
            kept += 1
        return kept
```

时间为 O((n+E)·α(n))，辅助空间为 O(n)。

## 边界与验证

判断两个点的奇偶关系前必须先完成查找和路径压缩。遇到冲突就跳过该边，不改变已有约束。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
