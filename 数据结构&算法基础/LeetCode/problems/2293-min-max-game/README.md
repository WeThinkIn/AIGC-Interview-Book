# 2293. 极大极小游戏

[力扣中国站原题](https://leetcode.cn/problems/min-max-game/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每轮将相邻两项配成一组，按新下标奇偶交替取最小值与最大值，直到只剩一项。

## 原地向前写入每轮配对结果

维护当前有效长度并逐轮减半。按新下标从小到大读取原来两倍下标处的一对数，计算后写回数组前部。

## 为什么成立

写入位置不会超过本次已读的最右位置，所以不会覆盖后续尚未读取的数。每轮生成的前缀恰好等于规则要求的新数组，全部轮次的处理量形成等比级数。

## Python 3 实现

```python
class Solution:
    def minMaxGame(self, nums):
        length = len(nums)
        while length > 1:
            length //= 2
            for i in range(length):
                a, b = nums[2 * i], nums[2 * i + 1]
                nums[i] = max(a, b) if i % 2 else min(a, b)
        return nums[0]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

初始长度是一时直接返回。输入长度为二的幂，每轮都可以两两配完，会改动原数组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
