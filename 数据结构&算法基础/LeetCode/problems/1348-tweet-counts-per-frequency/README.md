# 1348. 推文计数

[力扣中国站原题](https://leetcode.cn/problems/tweet-counts-per-frequency/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

记录不同推文的时间，按指定频率统计查询闭区间内各时间段的数量。

## 按名称保存有序时间并二分桶边界

同名记录按时间排序，顺序到达直接追加，乱序插入用二分定位。按起点开始划分左闭右开区间，用相邻边界下标差计数。

## 为什么成立

有序表中小于边界的数量就是首次不小于它的下标。两个边界对应的计数相减恰好保留桶内时间，同一时刻的多条记录也能独立统计。

## Python 3 实现

```python
from bisect import bisect_left, insort
from collections import defaultdict


class TweetCounts:
    def __init__(self):
        self.times = defaultdict(list)

    def recordTweet(self, tweetName, time):
        row = self.times[tweetName]
        if not row or time >= row[-1]:
            row.append(time)
        else:
            insort(row, time)

    def getTweetCountsPerFrequency(self, freq, tweetName, startTime, endTime):
        step = {"minute": 60, "hour": 3600, "day": 86400}[freq]
        row = self.times.get(tweetName, [])
        last = bisect_left(row, startTime)
        ans = []
        for start in range(startTime, endTime + 1, step):
            right = bisect_left(row, min(endTime + 1, start + step), lo=last)
            ans.append(right - last)
            last = right
        return ans
```

时间为 记录顺序时间均摊 O(1)，乱序 O(m)，查询 O(b log(m+2))，辅助空间为 O(N)，m 是该名称的记录数，N 是总记录数，b 是桶数。

## 边界与验证

末段截到 endTime+1，不能漏掉结束时刻。没有记录的名称仍按桶数返回零。

本地通过 1 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 哈希表 · 字符串 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
