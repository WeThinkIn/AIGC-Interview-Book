# 1703. 得到连续 K 个 1 的最少相邻交换次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-adjacent-swaps-for-k-consecutive-ones/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

求通过相邻交换得到 k 个连续一的最少步数。

## 扣除相邻间距后取滑动中位数

取原串中一的有序下标，第 i 个下标减去 i，抵消最终一之间的单位间距。对每个长度为 k 的窗口，利用前缀和计算到其中位数的绝对距离总和。

## 为什么成立

相同的一无需交叉，最终连续的一可取自原有次序中连续的 k 项。减去顺序下标后，所有目标位置变为同一个数。中位数最小化绝对距离和，且移动一格正对应一次与零的交换。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def minMoves(self, nums, k):
        pos = []
        for i, v in enumerate(nums):
            if v:
                pos.append(i - len(pos))
        p = list(accumulate(pos, initial=0))
        best = float("inf")
        for l in range(len(pos) - k + 1):
            mid = l + k // 2
            r = l + k
            x = pos[mid]
            cost = (mid - l) * x - p[mid] + p[l] + p[r] - p[mid] - (r - mid) * x
            if cost < best:
                best = cost
        return best
```

时间为 O(n)，辅助空间为 O(m)，m 为一的数量。

## 边界与验证

k 为一时不必移动。偶数项可选中间任一位置，重复的调整后坐标代表原本相邻的一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
