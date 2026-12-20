# 1353. 最多可以参加的会议数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-events-that-can-be-attended/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

每个会议可选择起止日期内的一天参加，每天只能参加一个，求最多可参加的个数。

## 优先参加最早结束的可选会议

按开始日期排序，将已开始且未过期的会议放入结束日期小根堆。每天取最先结束的会议，堆空时直接跳到下个开始日。

## 为什么成立

若最优日程今天选了另一个会议，可换成到期更早者。如果早到期者原来排在以后，将被换下的会议移到那天仍在其合法时间范围内，数量不减。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def maxEvents(self, events):
        events.sort()
        i = day = ans = 0
        ends = []
        while i < len(events) or ends:
            if not ends:
                day = events[i][0]
            while i < len(events) and events[i][0] <= day:
                heappush(ends, events[i][1])
                i += 1
            while ends and ends[0] < day:
                heappop(ends)
            if ends:
                heappop(ends)
                day += 1
                ans += 1
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

结束日当天仍可以参加，只有结束日早于今天才过期。多个会议的日期完全相同也要分别入堆。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
