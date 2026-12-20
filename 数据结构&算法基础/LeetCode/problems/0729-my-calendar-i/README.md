# 729. 我的日程安排表 I

[力扣中国站原题](https://leetcode.cn/problems/my-calendar-i/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/my-calendar-i/submissions/764155497/)已核对 107/107 个用例。运行时间 22 ms，击败 **97.60%**，内存 19.9 MB，击败 60.00%。 [查看同语言对比](../../官方判题.md)

日程以左闭右开区间表示，尝试加入新日程并拒绝任何时间重叠。

## 把已预订区间压成有序端点序列

将互不重叠日程的开始与结束时刻交替存放。二分查找严格大于新开始时刻的第一个端点，若位置为奇数则当前正在忙碌，否则只需检查下一个日程的起点。

## 为什么成立

端点每经过一次就切换忙闲状态。开始时空闲且结束时刻不超过下个日程的开始时刻，整个区间就都处于空闲状态。

## Python 3 实现

```python
from bisect import bisect_right


class MyCalendar:
    def __init__(self):
        self.ends = []

    def book(self, start, end):
        i = bisect_right(self.ends, start)
        if i % 2 or (i < len(self.ends) and self.ends[i] < end):
            return False
        self.ends[i:i] = [start, end]
        return True
```

时间为 查找 O(log n)，成功插入最坏 O(n)，辅助空间为 O(n)。

## 边界与验证

相邻日程可以在同一时刻结束和开始。二分用右边界，能正确跨过一对相等端点。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 线段树 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
