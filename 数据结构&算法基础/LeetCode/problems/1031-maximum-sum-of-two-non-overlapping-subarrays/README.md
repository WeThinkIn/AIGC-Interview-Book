# 1031. 两个无重叠子数组的最大和

[力扣中国站原题](https://leetcode.cn/problems/maximum-sum-of-two-non-overlapping-subarrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

选出长度分别指定且互不重叠的两个连续子数组，求元素总和的最大值。

## 固定右侧窗口，维护左侧最佳窗口

使用前缀和求窗口和。枚举后一个窗口的起点，同时更新所有在此前结束的固定长度窗口的最大和，再交换两个长度重做一次。

## 为什么成立

对每个固定右段，所有合法左段都终止在其起点之前，最大值可以随起点单调向右维护。两种长度顺序覆盖所有互不重叠的组合。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def maxSumTwoNoOverlap(self, nums, firstLen, secondLen):
        p = list(accumulate(nums, initial=0))

        def score(a, b):
            left = answer = 0
            for i in range(a, len(nums) - b + 1):
                left = max(left, p[i] - p[i - a])
                answer = max(answer, left + p[i + b] - p[i])
            return answer

        return max(score(firstLen, secondLen), score(secondLen, firstLen))
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

两段可以恰好相接。输入均为非负数，历史最大和可以从零开始。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
