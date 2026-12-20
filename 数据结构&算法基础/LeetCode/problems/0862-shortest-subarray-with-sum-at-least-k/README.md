# 862. 和至少为 K 的最短子数组

[力扣中国站原题](https://leetcode.cn/problems/shortest-subarray-with-sum-at-least-k/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

在允许负数的数组中找总和至少为 k 的最短非空连续段。

## 单调双端队列维护前缀和候选

按前缀和严格递增保存可能的起点。新前缀到来时先从队首取出已经满足阈值的起点并更新长度，再从队尾删除前缀和不小于当前值的候选。

## 为什么成立

已满足条件的起点遇到更晚的终点只会得到更长区间。若较晚起点还有更小或相同的前缀和，它对将来任何终点都至少同样容易达标且区间更短。两端删除都不会错失最优解。

## Python 3 实现

```python
from collections import deque


class Solution:
    def shortestSubarray(self, nums, k):
        q = deque([(0, 0)])
        value = 0
        answer = len(nums) + 1
        for i, x in enumerate(nums, 1):
            value += x
            while q and value - q[0][1] >= k:
                answer = min(answer, i - q.popleft()[0])
            while q and q[-1][1] >= value:
                q.pop()
            q.append((i, value))
        return answer if answer <= len(nums) else -1
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

初始空前缀的位置为零。负数破坏普通滑窗的单调性，必须保留多个候选起点。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
