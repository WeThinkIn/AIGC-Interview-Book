# 2589. 完成所有任务的最少时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-to-complete-all-tasks/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

一台电脑可同时运行任意任务，每个任务在指定闭区间内要求若干开机时刻，求最短总开机时间。

## 按最早结束处理任务，用栈合并开机区间

按结束时刻递增处理任务。用有序栈存互不相邻的开机区间及累计长度，二分找出已覆盖的时长。若仍有缺口，从任务尾部向左补足，并合并接触到的已有区间。

## 为什么成立

当前任务缺少的时刻必须补足。将新选时刻尽量向右移动，不会使任一结束更晚且原本覆盖旧时刻的任务失去覆盖。每个区间最多入栈和出栈一次。

## Python 3 实现

```python
from bisect import bisect_left
from operator import itemgetter


class Solution:
    def findMinimumTime(self, tasks):
        tasks.sort(key=itemgetter(1))
        runs = [(-2, -2, 0)]
        for s, e, need in tasks:
            i = bisect_left(runs, (s,)) - 1
            _, r, pref = runs[i]
            need -= runs[-1][2] - pref + max(0, r - s + 1)
            if need <= 0:
                continue
            while e - runs[-1][1] <= need:
                l, r, _ = runs.pop()
                need += r - l + 1
            runs.append((e - need + 1, e, runs[-1][2] + need))
        return runs[-1][2]
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

已有区间可能跨过当前起点，只计算它从起点开始的部分。相邻开机区间也要合并。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
