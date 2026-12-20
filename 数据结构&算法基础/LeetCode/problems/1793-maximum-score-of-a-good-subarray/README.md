# 1793. 好子数组的最大分数

[力扣中国站原题](https://leetcode.cn/problems/maximum-score-of-a-good-subarray/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

找包含下标 k 的子数组，使区间最小值与长度的乘积最大。

## 从指定下标向较大邻居扩展

从只含 k 的区间开始，每次比较左右相邻可加入的值，优先向较大的一边扩展，同时维护最小值和历史最佳分数。

## 为什么成立

固定任意阈值，在最小值降到阈值以下之前，贪心一定会纳入包含 k 且所有元素不低于该阈值的整段。将阈值取为最优区间的最小值，扩展过程中必能得到至少同样大的分数。

## Python 3 实现

```python
class Solution:
    def maximumScore(self, nums, k):
        i = j = k
        low = best = nums[k]
        n = len(nums)
        while i or j + 1 < n:
            if j + 1 == n or i and nums[i - 1] > nums[j + 1]:
                i -= 1
                low = min(low, nums[i])
            else:
                j += 1
                low = min(low, nums[j])
            best = max(best, low * (j - i + 1))
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

一侧到达边界后只能向另一侧走。单元素区间也需要比较。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
