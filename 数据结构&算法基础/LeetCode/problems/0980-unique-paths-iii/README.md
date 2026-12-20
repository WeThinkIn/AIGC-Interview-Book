# 980. 不同路径 III

[力扣中国站原题](https://leetcode.cn/problems/unique-paths-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

在有障碍的网格中从起点走到终点，每个可走格子必须恰好经过一次，求路径条数。

## 记忆化搜索当前位置与剩余格子集合

给 v 个非障碍格子编号并预存各自邻居的位掩码。每次从邻居与剩余格子的交集中取一个位置继续，缓存相同局面的答案。

## 为什么成立

剩余可用格子和当前格子完全决定后续选择。按第一步去向拆分后各类路径互不相交，且每步都会移除一格。

## Python 3 实现

```python
from functools import cache


class Solution:
    def uniquePathsIII(self, grid):
        ids = {
            (i, j): k
            for k, (i, j) in enumerate(
                (i, j)
                for i, row in enumerate(grid)
                for j, x in enumerate(row)
                if x != -1
            )
        }
        edges = [0] * len(ids)
        for (i, j), k in ids.items():
            if grid[i][j] == 1:
                start = k
            if grid[i][j] == 2:
                end = k
            for pos in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if pos in ids:
                    edges[k] |= 1 << ids[pos]

        @cache
        def count(u, left):
            if u == end:
                return int(left == 0)
            candidates = edges[u] & left
            total = 0
            while candidates:
                bit = candidates & -candidates
                total += count(bit.bit_length() - 1, left ^ bit)
                candidates ^= bit
            return total

        return count(start, ((1 << len(ids)) - 1) ^ (1 << start))
```

时间为 O(v·2ᵛ)，辅助空间为 O(v·2ᵛ)。

## 边界与验证

若提前到达终点，不能继续离开后再返回。只有终点与剩余集合为空同时成立才计一条。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 回溯 · 哈密顿通路

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
