# 2365. 任务调度器 II

[力扣中国站原题](https://leetcode.cn/problems/task-scheduler-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

必须按原顺序完成全部任务，两个同类任务之间至少间隔指定天数，求完成所需最少天数。

## 按任务顺序直接跳到最早合法日期

记录当前结束日期以及每类任务上次执行的日期。下一个日期取前项完成后一天与同类冷却结束后一天的较大值。

## 为什么成立

这两个日期都是任何合法安排都不能早于的下界。越早完成当前任务，越不会推迟以后任务的最早可用日期，按顺序逐个取下界即可得到整体最早结束时间。

## Python 3 实现

```python
class Solution:
    def taskSchedulerII(self, tasks, space):
        day = 0
        last = {}
        for x in tasks:
            day = max(day + 1, last.get(x, -space) + space + 1)
            last[x] = day
        return day
```

时间为 O(n)，辅助空间为 O(d)，d 为任务种类数。

## 边界与验证

第一次出现的任务没有冷却限制。两次相同任务的执行日期之差至少是间隔数加一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
