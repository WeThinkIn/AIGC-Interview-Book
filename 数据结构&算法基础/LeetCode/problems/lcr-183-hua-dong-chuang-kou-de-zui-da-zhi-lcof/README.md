# LCR 183. 望远镜中最高的海拔

[力扣中国站原题](https://leetcode.cn/problems/hua-dong-chuang-kou-de-zui-da-zhi-lcof/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

窗口每次向右移动一格，输出每个长度为 k 的窗口中的最大元素。

## 用递减队列维护尚可能成为最大值的下标

队首移除过期下标。新元素入队前，从尾部删除所有不大于它的值对应的下标。完整窗口出现后，队首下标给出答案。

## 为什么成立

被删去的旧元素不比新元素大，又会更早离开。未来任何包含旧元素的窗口也包含新元素。每个下标只进队一次、出队至多一次。

## Python 3 实现

```python
from collections import deque


class Solution:
    def maxAltitude(self, nums: list[int], k: int) -> list[int]:
        candidates = deque()
        values = []
        for i, x in enumerate(nums):
            if candidates and candidates[0] <= i - k:
                candidates.popleft()
            while candidates and nums[candidates[-1]] <= x:
                candidates.pop()
            candidates.append(i)
            if i >= k - 1:
                values.append(nums[candidates[0]])
        return values
```

时间为 O(n)，辅助空间为 O(k)。

## 边界与验证

队里要保存下标才能准确判断过期。相等时留下更新的下标，可以避免长等值段撑满队列。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 滑动窗口 · 单调队列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
