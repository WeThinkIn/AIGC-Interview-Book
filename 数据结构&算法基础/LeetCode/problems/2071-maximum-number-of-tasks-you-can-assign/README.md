# 2071. 你可以安排的最多任务数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-tasks-you-can-assign/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

每名工人至多完成一项任务，有限的药丸可提高能力，求能完成的最多任务数。

## 二分任务数并按工人能力升序维护可选任务

验证 k 项时只考虑最轻的 k 项和最强的 k 人。按能力递增，把当前吃药后够得着的任务加入队列。能直接做就做最轻任务，否则用一颗药做队列最重任务。

## 为什么成立

若能直接做最轻任务，把原计划中的其他任务交给不弱于当前的工人，至多沿用当前本要用的药。若必须吃药，拿走最重的可做任务后，其他人接手更轻任务不会额外耗药。可完成数向下封闭，适合二分。

## Python 3 实现

```python
from collections import deque


class Solution:
    def maxTaskAssign(self, tasks, workers, pills, strength):
        tasks = sorted(tasks)
        workers = sorted(workers)

        def ok(k):
            left = pills
            ready = deque()
            i = 0
            for j in range(len(workers) - k, len(workers)):
                x = workers[j]
                while i < k and tasks[i] <= x + strength:
                    ready.append(tasks[i])
                    i += 1
                if not ready:
                    return False
                if ready[0] <= x:
                    ready.popleft()
                elif left:
                    left -= 1
                    ready.pop()
                else:
                    return False
            return True

        lo, hi = 0, min(len(tasks), len(workers))
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if ok(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo
```

时间为 O(n log n+m log m+k log(k+1))，k 为两数组长度的较小值，辅助空间为 O(n+m)。

## 边界与验证

队列为空说明当前最弱工人即使用药也无法分配。无药或增益为零时同样适用。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 队列 · 数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
