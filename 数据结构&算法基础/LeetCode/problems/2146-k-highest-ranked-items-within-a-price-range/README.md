# 2146. 价格范围内最高排名的 K 样物品

[力扣中国站原题](https://leetcode.cn/problems/k-highest-ranked-items-within-a-price-range/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

从网格起点出发，返回价格在区间内、按最短距离再按价格和坐标排名的前 k 件商品。

## 分层广搜并只选当前层所需的商品

按距离分层搜索可通行格子，入队时保存价格并在原网格标记已访问。每层按价格、行号和列号取所需的最小若干项。

## 为什么成立

广搜首次发现的距离就是最短距离。距离优先于其他条件，因此同层内部排好后能直接接在已有结果之后，凑满 k 项时下一层不可能替换它们。

## Python 3 实现

```python
from heapq import nsmallest


class Solution:
    def highestRankedKItems(self, grid, pricing, start, k):
        m, n = len(grid), len(grid[0])
        lo, hi = pricing
        x, y = start
        level = [(x, y, grid[x][y])]
        grid[x][y] = 0
        ans = []
        while level:
            picks = []
            nxt = []
            for i, j, price in level:
                if lo <= price <= hi:
                    picks.append((price, i, j))
                for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if 0 <= a < m and 0 <= b < n and grid[a][b]:
                        nxt.append((a, b, grid[a][b]))
                        grid[a][b] = 0
            ans.extend([i, j] for _, i, j in nsmallest(k - len(ans), picks))
            if len(ans) == k:
                break
            level = nxt
        return ans
```

时间为 O(mn log(k+1))，辅助空间为 O(mn)。

## 边界与验证

起点本身可能是商品。标记会改写网格，有保留原图的需要时应先复制。可达商品不足 k 件就全部返回。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
