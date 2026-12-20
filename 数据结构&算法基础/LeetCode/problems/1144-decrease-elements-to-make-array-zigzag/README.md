# 1144. 递减元素使数组呈锯齿状

[力扣中国站原题](https://leetcode.cn/problems/decrease-elements-to-make-array-zigzag/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

每次可把一个元素减一，求使数组严格交替上升和下降的最少操作次数。

## 枚举谷底下标的奇偶性

分别考虑偶数下标和奇数下标作为谷底。每个谷底只需降到比较小邻居少一，已经低于邻居时不用操作。

## 为什么成立

峰顶下降只会收紧相邻谷底的限制，最优方案无需主动降低峰顶。同一组谷底之间不相邻，可独立计算最小代价。

## Python 3 实现

```python
class Solution:
    def movesToMakeZigzag(self, nums):
        cost = [0, 0]
        n = len(nums)
        for i, x in enumerate(nums):
            a = nums[i - 1] if i else float("inf")
            b = nums[i + 1] if i + 1 < n else float("inf")
            cost[i % 2] += max(0, x - min(a, b) + 1)
        return min(cost)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

首尾只与唯一邻居比较，缺少的邻居用正无穷表示。单元素数组无须操作。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
