# 983. 最低票价

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-for-tickets/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

按给出的出行日期购买一天、七天或三十天通票，求覆盖全部出行的最小费用。

## 用两个队列保留有效周票与月票

按日期处理。每次把从今天起购买周票和月票的总花费加入各自队尾，移除过期方案，再把两队队首与购买日票比较。

## 为什么成立

通票可以从首个实际使用日开始购买，不会缩短有效覆盖。此前最小费用随出行日数单调不减，同类票的候选总价也递增，未过期的最小者就在队首。

## Python 3 实现

```python
from collections import deque


class Solution:
    def mincostTickets(self, days, costs):
        week = deque()
        month = deque()
        best = 0
        for day in days:
            while week and week[0][0] + 7 <= day:
                week.popleft()
            while month and month[0][0] + 30 <= day:
                month.popleft()
            week.append((day, best + costs[1]))
            month.append((day, best + costs[2]))
            best = min(best + costs[0], week[0][1], month[0][1])
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

从第 d 天开始的七天票覆盖到 d+6。出行日互异，因此两个队列长度都受固定票期限制。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
