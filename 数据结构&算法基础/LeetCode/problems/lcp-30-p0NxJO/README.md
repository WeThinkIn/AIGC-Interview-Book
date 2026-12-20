# LCP 30. 魔塔游戏

[力扣中国站原题](https://leetcode.cn/problems/p0NxJO/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

从一点生命值开始，允许把负数房间移到末尾，求全程生命值为正的最少调整次数。

## 在生命值不足时推迟最大损失

总和为负时无法通关。顺序累计变化，用最小堆保存已遇到且尚未推迟的负数。若生命值不再为正，就把绝对损失最大的房间移到末尾。

## 为什么成立

第一次失效的前缀至少要推迟一个负数。选择其中最小值可使当前余额最大，并且此前各段只会改善。延迟部分全为负数，最终余额为正便能安全走完。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def magicTower(self, nums):
        if sum(nums) < 0:
            return -1
        life = 1
        heap = []
        ans = 0
        for v in nums:
            life += v
            if v < 0:
                heappush(heap, v)
            if life <= 0:
                life -= heappop(heap)
                ans += 1
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

初始生命值是一，恰好为零也不合格。一次失效只需推迟一个房间，因为其中包含刚引发失效的那次损失。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
