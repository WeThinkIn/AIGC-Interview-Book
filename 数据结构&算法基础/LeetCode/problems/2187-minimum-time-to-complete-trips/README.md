# 2187. 完成旅途的最少时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-to-complete-trips/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

多辆车独立完成往返任务，求累计趟数达到目标所需的最少时间。

## 二分首次完成目标趟数的时刻

用最快车辆单独完成全部任务的时间作上界。二分候选时间，把每辆车能完成的整趟数相加，达到目标就提前结束判断。

## 为什么成立

给定时刻每辆车的最大完成趟数由整除确定，各车可同时行驶，因此总和可达。总趟数随时间单调不减，可以二分第一个足够的时刻。

## Python 3 实现

```python
class Solution:
    def minimumTime(self, time, totalTrips):
        lo = 0
        fast = min(time)
        hi = fast * totalTrips
        while lo < hi:
            mid = (lo + hi) // 2
            trips = 0
            for t in time:
                trips += mid // t
                if trips >= totalTrips:
                    break
            if trips >= totalTrips:
                hi = mid
            else:
                lo = mid + 1
        return lo
```

时间为 O(n log(1 + T))，T 为最快车辆单独完成目标的用时，辅助空间为 O(1)。

## 边界与验证

只计整趟，恰好到达目标的时刻要保留。多辆车同时完成也按各自趟数累加。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
