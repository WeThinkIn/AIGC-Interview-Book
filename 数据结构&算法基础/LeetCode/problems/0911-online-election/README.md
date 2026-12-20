# 911. 在线选举

[力扣中国站原题](https://leetcode.cn/problems/online-election/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每次查询某一时刻得票最多的人，同票时以最近获票者为准。

## 只记录领先者发生变化的时间

投票时累加票数，一旦新票让某人达到或超过最高票数，就把他作为领先者。只在领先者变化时记下时间和人选。

## 为什么成立

每次只有获票者的排名可能上升，达到原最高票也能凭最近一票胜出。相邻变化之间答案不变，取不晚于查询时刻的最后一次变化即可。

## Python 3 实现

```python
from bisect import bisect_right


class TopVotedCandidate:
    def __init__(self, persons, times):
        self.times = []
        self.leaders = []
        counts = [0] * len(persons)
        top = 0
        for who, t in zip(persons, times):
            counts[who] += 1
            if counts[who] >= top:
                top = counts[who]
                if not self.leaders or self.leaders[-1] != who:
                    self.times.append(t)
                    self.leaders.append(who)

    def q(self, t):
        return self.leaders[bisect_right(self.times, t) - 1]
```

时间为 构造 O(n)，单次查询 O(log(c+1))，辅助空间为 O(n)，构造后保留 O(c)。

## 边界与验证

c 为领先者变化记录数，含初始记录。查询时刻保证不早于首票，恰好发生投票时应包含该票。

本地通过 1 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
