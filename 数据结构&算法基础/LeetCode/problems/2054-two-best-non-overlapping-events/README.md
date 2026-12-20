# 2054. 两个最好的不重叠活动

[力扣中国站原题](https://leetcode.cn/problems/two-best-non-overlapping-events/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

至多参加两场日期互不重叠的活动，求价值总和的最大值。

## 按结束时间记录单场最高价值的变化点

按结束时间排序，保存单场最高价值每次上升时的结束时间。把当前活动视为最后一场，在记录中二分严格早于当前开始日的最高单场价值。

## 为什么成立

任何双活动方案必有一场较晚活动，另一场要在它开始前结束。较晚结束且没有更高价值的旧活动不会优于此前纪录，故只保留上升点即可找全最优搭配。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def maxTwoEvents(self, events):
        ends = []
        scores = [0]
        ans = 0
        for l, r, x in sorted(events, key=lambda e: e[1]):
            ans = max(ans, x + scores[bisect_left(ends, l)])
            if x > scores[-1]:
                scores.append(x)
                ends.append(r)
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

同日结束和开始仍算重叠。找不到更早活动时加零，覆盖只参加一场的方案。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
