# 1696. 跳跃游戏 VI

[力扣中国站原题](https://leetcode.cn/problems/jump-game-vi/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

从首项出发，每次向右跳一到 k 步并累加经过的值，求到达末项时的最高得分。

## 用单调队列查询前 k 个可达位置的最佳得分

按位置计算到达该点的最优分数，队列维护前 k 个位置内分数递减的候选。取队首转移，再从队尾去掉不优于当前项的候选。

## 为什么成立

更晚的下标能在更晚的窗口里继续使用，得分不低时可以永久取代较早候选。队首给出所有合法前驱中的最大得分，每项只进出队列一次。

## Python 3 实现

```python
from collections import deque


class Solution:
    def maxResult(self, nums, k):
        q = deque([(0, nums[0])])
        for i in range(1, len(nums)):
            if i - q[0][0] > k:
                q.popleft()
            val = nums[i] + q[0][1]
            while q and q[-1][1] <= val:
                q.pop()
            q.append((i, val))
        return q[-1][1]
```

时间为 O(n)，辅助空间为 O(k)。

## 边界与验证

必须从首项出发且最终落在末项，不能因中间得分为负就重新开始。最后加入的队尾是终点状态。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 动态规划 · 单调队列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
