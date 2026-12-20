# 2398. 预算内的最多机器人数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-robots-within-budget/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

选连续一段机器人，费用为最大充电时间加上段长乘运行费用之和，求预算内最大长度。

## 单调队列维护充电峰值，滑动窗口维护运行总费

扩展右端时将不大于新充电值的队尾弹出，队首就是当前最大值。同时维护运行费用总和，若超预算就移动左端并移除过期下标。

## 为什么成立

所有费用均为正，扩展不会降低开销，已被淘汰的左端不会因右端继续前进而重新可行。较早且不更大的充电值总会被较晚的值遮住，每个下标进出队列至多一次。

## Python 3 实现

```python
from collections import deque


class Solution:
    def maximumRobots(self, chargeTimes, runningCosts, budget):
        q = deque()
        left = total = best = 0
        for i, x in enumerate(chargeTimes):
            while q and chargeTimes[q[-1]] <= x:
                q.pop()
            q.append(i)
            total += runningCosts[i]
            while q and chargeTimes[q[0]] + (i - left + 1) * total > budget:
                if q[0] == left:
                    q.popleft()
                total -= runningCosts[left]
                left += 1
            best = max(best, i - left + 1)
        return best
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

费用等于预算时可以保留。若单个机器人也超出预算，要允许队列清空并得到零长度。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
