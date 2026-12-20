# LCP 04. 覆盖

[力扣中国站原题](https://leetcode.cn/problems/broken-board-dominoes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

棋盘有坏格，每块骨牌覆盖两个相邻的可用格，求最多能摆多少块。

## 把骨牌覆盖改写成二分图最大匹配

按行号与列号之和的奇偶性给格子染色。只从一种颜色的格子向另一种颜色的相邻可用格连边。逐个尝试给左侧格子找到匹配，已占用时沿交替路径调整旧配对。

## 为什么成立

每块骨牌正好连接异色格子，互不重叠对应匹配边没有公共端点。增广成功时边数加一，找不到增广路时由增广路定理知匹配最大。

## Python 3 实现

```python
class Solution:
    def domino(self, n: int, m: int, broken: list[list[int]]) -> int:
        blocked = {r * m + c for r, c in broken}
        edges = {}
        for r in range(n):
            for c in range(r & 1, m, 2):
                u = r * m + c
                if u not in blocked:
                    edges[u] = [
                        x * m + y
                        for x, y in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                        if 0 <= x < n and 0 <= y < m and x * m + y not in blocked
                    ]
        matched = [-1] * (n * m)
        seen = [-1] * (n * m)

        def extend(u, stamp):
            for v in edges[u]:
                if seen[v] != stamp:
                    seen[v] = stamp
                    if matched[v] == -1 or extend(matched[v], stamp):
                        matched[v] = u
                        return True
            return False

        return sum(extend(u, u) for u in edges)
```

时间为 O((nm)²) 上界，辅助空间为 O(nm)。

## 边界与验证

坏格既不能作起点也不能作终点。每次增广使用独立访问标记，避免把同一搜索中已尝试的右侧格子反复加入。

本地通过 2 组公开输入和 752 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 图 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
