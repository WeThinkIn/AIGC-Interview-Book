# 2498. 青蛙过河 II

[力扣中国站原题](https://leetcode.cn/problems/frog-jump-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

从最左石头跳到最右再回到起点，中间每块石头最多落脚一次，求最大单跳距离的最小值。

## 隔一块跳跃，去程和回程分别使用两种下标

只有两块石头时直接取距离。其他情况枚举所有相隔一个下标的石头，返回这些跨度中的最大值。

## 为什么成立

任意连续三块石头的中间一块至多供单程使用，另一个方向必须有一步跨过它，至少达到两端跨度。去程和回程分别走奇偶下标的中间石头，就能保证每跳最多跨两个下标，从而同时达到所有下界的最大值。

## Python 3 实现

```python
class Solution:
    def maxJump(self, stones):
        if len(stones) == 2:
            return stones[1] - stones[0]
        return max(stones[i] - stones[i - 2] for i in range(2, len(stones)))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

首末端衔接时可能只跳过一个间隔，它不会大于相邻的跨两段距离。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
