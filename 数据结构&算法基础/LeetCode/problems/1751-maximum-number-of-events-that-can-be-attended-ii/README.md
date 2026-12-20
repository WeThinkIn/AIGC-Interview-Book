# 1751. 最多可以参加的会议数目 II

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-events-that-can-be-attended-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

挑选最多 k 场日期互不重叠的会议，最大化价值总和。

## 按会议结束日排序并滚动更新次数限制

按结束日排序并预先二分出每场之前能兼容的会议数量。逐轮增加可参加次数，扫描前缀时比较跳过本场与参加本场加上轮兼容前缀的价值。

## 为什么成立

最优方案是否选择当前末场将所有情况分为两类。选择它时，其他会议一定来自结束日严格早于本场开始日的前缀。跳过则继承本轮更短前缀的最优值。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def maxValue(self, events, k):
        events = sorted(events, key=lambda e: e[1])
        ends = [e[1] for e in events]
        prev = [bisect_left(ends, s) for s, _, _ in events]
        old = [0] * (len(events) + 1)
        for _ in range(k):
            cur = [0]
            for i, (_, _, v) in enumerate(events):
                cur.append(max(cur[-1], v + old[prev[i]]))
            if old == cur:
                break
            old = cur
        return old[-1]
```

时间为 O(n log n+kn)，辅助空间为 O(n)。

## 边界与验证

会议首尾日期都占用。若一整轮状态都不变，后续应用相同转移也不会再变。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
