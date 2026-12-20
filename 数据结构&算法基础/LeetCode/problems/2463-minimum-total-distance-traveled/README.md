# 2463. 最小移动总距离

[力扣中国站原题](https://leetcode.cn/problems/minimum-total-distance-traveled/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

机器人和有维修容量的工厂位于数轴上，求让全部机器人得到维修所需的最小总移动距离。

## 利用有序匹配和单调队列优化工厂分配

两边按位置排序。对当前工厂计算前 i 个机器人到它的距离前缀 P[i]。若它接收第 j+1 至 i 个机器人，代价是旧状态加 P[i]−P[j]，用单调队列维护容量范围内旧状态减 P[j] 的最小值。

## 为什么成立

在线上两条交叉匹配交换终点不会增加绝对距离之和，因此存在按顺序连续分配的最优解。若机器人会经过尚有空位的较近工厂，改在那里维修不会增大距离。容量使可选 j 构成滑动窗口，队首给出准确的最小值。

## Python 3 实现

```python
from collections import deque


class Solution:
    def minimumTotalDistance(self, robot, factory):
        robot.sort()
        factory.sort()
        n = len(robot)
        dp = [0] + [float("inf")] * n
        for x, capacity in factory:
            window = deque([(0, 0)])
            prefix = 0
            nxt = [0] * (n + 1)
            for i, v in enumerate(robot, 1):
                prefix += abs(v - x)
                value = dp[i] - prefix
                while window and window[-1][1] >= value:
                    window.pop()
                window.append((i, value))
                while window[0][0] < i - capacity:
                    window.popleft()
                nxt[i] = window[0][1] + prefix
            dp = nxt
        return dp[n]
```

时间为 O(nm + n log n + m log m)，n 为机器人数量，m 为工厂数，辅助空间为 O(n + m)。

## 边界与验证

工厂可以一个机器人也不接收，对应 j 等于 i。容量为零时整行应保持不变。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
