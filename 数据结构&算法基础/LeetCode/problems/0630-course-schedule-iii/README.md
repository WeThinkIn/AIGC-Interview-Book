# 630. 课程表 III

[力扣中国站原题](https://leetcode.cn/problems/course-schedule-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/course-schedule-iii/submissions/764150122/)已核对 97/97 个用例。运行时间 37 ms，击败 **83.97%**，内存 23.6 MB，击败 11.54%。 [查看同语言对比](../../官方判题.md)

每次只能学习一门课，求截止日前能修完的最多课程数。

## 按截止日期安排并替换最长课程

按截止日期升序考虑课程。能放下就接受，放不下时只在当前课更短时替换已经选中的最长课程。

## 为什么成立

可行课表总能按截止日期排序。逐步加入新课时，若前缀超期，任何解都必须舍弃一门；舍弃耗时最长的课能留下最多可用时间，且更早的截止日期不会被破坏。这个交换使后续可完成的课程数不会变少。

## Python 3 实现

```python
from heapq import heappush, heapreplace


class Solution:
    def scheduleCourse(self, courses):
        taken = []
        day = 0
        for duration, end in sorted(courses, key=lambda x: x[1]):
            if day + duration <= end:
                day += duration
                heappush(taken, -duration)
            elif taken and -taken[0] > duration:
                day += duration + heapreplace(taken, -duration)
        return len(taken)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

恰好在截止日完成也算通过。堆中存负时长，替换时要把被删课程的耗时扣除。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
