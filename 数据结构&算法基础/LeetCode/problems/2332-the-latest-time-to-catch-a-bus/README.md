# 2332. 坐上公交的最晚时间

[力扣中国站原题](https://leetcode.cn/problems/the-latest-time-to-catch-a-bus/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

乘客按到达先后搭乘有座位的公交，求不和已有乘客同时到达且能上车的最晚时间。

## 先模拟正常上车，再逆向寻找最近的空时刻

排序并按时间依次给公交安排已有乘客。末班有空位就从发车时间开始，满员则从最后一个上车乘客的到达时间开始，遇到有人占用该时刻就向前退一。

## 为什么成立

末班空位存在时，任何不晚于发车的空时刻都足够。末班已满时，必须在最后上车者之前排队，这样即使导致其他乘客后移也能占到一个席位。倒序跳过连续的占用时刻就得到最大可行值。

## Python 3 实现

```python
class Solution:
    def latestTimeCatchTheBus(self, buses, passengers, capacity):
        buses.sort()
        passengers.sort()
        j = 0
        for t in buses:
            seats = capacity
            while seats and j < len(passengers) and passengers[j] <= t:
                j += 1
                seats -= 1
        ans = buses[-1] if seats else passengers[j - 1]
        while j and passengers[j - 1] == ans:
            j -= 1
            ans -= 1
        return ans
```

时间为 O(n log n + m log m)，辅助空间为 O(n + m)，来自排序。

## 边界与验证

末班可能完全没有人上车，此时不能访问不存在的乘客。现有到达时间至少为二，最坏也能选到一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
