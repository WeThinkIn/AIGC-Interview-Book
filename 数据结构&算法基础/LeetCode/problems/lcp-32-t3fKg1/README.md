# LCP 32. 批量处理任务

[力扣中国站原题](https://leetcode.cn/problems/t3fKg1/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

每个任务在指定闭区间内需要若干个开机时刻，不同任务可以同时运行，求最少开机总时长。

## 按结束时间排序，优先填最靠右的空闲时刻

按右端点递增处理任务。用互不相邻的连续开机段及其累计长度表示已选择的时刻。二分定位任务起点，算出已有覆盖量，再从当前右端往前补足，遇到旧段便合并。

## 为什么成立

若必须新增某个时刻，移动到当前范围内更晚的未选时刻不会影响已经满足的任务。后续任务结束更晚，只要原来能用这个时刻，向右移后仍能用。每个区间只入栈出栈各一次。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def processTasks(self, tasks: list[list[int]]) -> int:
        tasks.sort(key=lambda t: t[1])
        # 三元组为选中区间的左右端和截至这段的总开机时长。
        chosen = [(-2, -2, 0)]
        for start, end, duration in tasks:
            idx = bisect_left(chosen, (start,)) - 1
            _, right, total = chosen[idx]
            covered = chosen[-1][2] - total + max(0, right - start + 1)
            missing = duration - covered
            if missing <= 0:
                continue
            while end - chosen[-1][1] <= missing:
                lo, hi, _ = chosen.pop()
                missing += hi - lo + 1
            chosen.append((end - missing + 1, end, chosen[-1][2] + missing))
        return chosen[-1][2]
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

端点也计入可执行时间。合并旧段时要把原来的段长计入新区间长度，避免重复计费或漏算长度。

本地通过 2 组公开输入和 241 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
