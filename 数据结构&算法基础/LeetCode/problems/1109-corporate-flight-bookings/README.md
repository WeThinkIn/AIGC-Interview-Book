# 1109. 航班预订统计

[力扣中国站原题](https://leetcode.cn/problems/corporate-flight-bookings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

给定多条连续航班的预订记录，返回每个航班累计预订的座位数。

## 用差分数组叠加航班闭区间预订

从起始航班增加座位数，在末航班的下一站撤销这次增量。最后取差分数组的前缀和。

## 为什么成立

一条记录的正增量从起点起生效，直至末点之后被同量负增量抵消。前缀和满足线性叠加，可一次恢复全部记录的总贡献。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def corpFlightBookings(self, bookings, n):
        diff = [0] * n
        for a, b, k in bookings:
            diff[a - 1] += k
            if b < n:
                diff[b] -= k
        return list(accumulate(diff))
```

时间为 O(m+n)，辅助空间为 O(n)。

## 边界与验证

输入按一开始编号，数组按零开始。终点已是最后一班时无须写入范围外的撤销项。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
