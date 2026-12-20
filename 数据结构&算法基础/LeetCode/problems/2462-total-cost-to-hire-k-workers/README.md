# 2462. 雇佣 K 位工人的总代价

[力扣中国站原题](https://leetcode.cn/problems/total-cost-to-hire-k-workers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每轮从当前队伍开头或末尾指定数量的工人中选费用最低者，同费取较小下标，求雇佣 k 人的总费用。

## 两个小根堆分别维护前后候选池

前后候选各建一个小根堆，比较堆顶并优先取前堆的平价候选。哪边取走一人就从中间尚未入堆的同侧补一人，直到没有可补位置。

## 为什么成立

前堆里所有原始下标均早于后堆，跨堆同费时选前堆正确。堆内同费者被取走哪一个不影响剩余费用多重集与下一位补充者，因此只需保存费用。

## Python 3 实现

```python
from heapq import heapify, heappop, heappush


class Solution:
    def totalCost(self, costs, k, candidates):
        n = len(costs)
        c = candidates
        if 2 * c >= n:
            return sum(sorted(costs)[:k])
        left = costs[:c]
        right = costs[n - c :]
        heapify(left)
        heapify(right)
        i, j = c, n - c - 1
        total = 0
        for _ in range(k):
            if not right or left and left[0] <= right[0]:
                total += heappop(left)
                if i <= j:
                    heappush(left, costs[i])
                    i += 1
            else:
                total += heappop(right)
                if i <= j:
                    heappush(right, costs[j])
                    j -= 1
        return total
```

时间为 O(c + k log(c+1))，候选覆盖全数组时 O(n log n)，辅助空间为 O(c)，候选池大小为 c。

## 边界与验证

若两端候选一开始就覆盖全体，之后也会始终覆盖全体，可以直接取全局最小的 k 个费用。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 模拟 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
