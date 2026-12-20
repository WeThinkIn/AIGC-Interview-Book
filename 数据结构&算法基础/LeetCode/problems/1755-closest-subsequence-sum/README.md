# 1755. 最接近目标值的子序列和

[力扣中国站原题](https://leetcode.cn/problems/closest-subsequence-sum/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

从数组中任选一个子序列，使它的和与目标的绝对差最小。

## 折半枚举子集和并从两端逼近目标

把数组平分，分别枚举去重后的子集和并排序。从左半最小值和右半最大值开始，和偏小时增大左项，偏大时减小右项。

## 为什么成立

任意子序列的和都能分解为两边各一个子集和。当前和偏小时，更小的右项只会使该左项更差，因此可淘汰左项。另一方向同理。

## Python 3 实现

```python
class Solution:
    def minAbsDifference(self, nums, goal):
        def sums(a):
            s = {0}
            for x in a:
                s.update([x + y for y in s])
            return sorted(s)

        h = len(nums) // 2
        a, b = sums(nums[:h]), sums(nums[h:])
        i, j = 0, len(b) - 1
        best = abs(goal)
        while i < len(a) and j >= 0:
            delta = a[i] + b[j] - goal
            if not delta:
                return 0
            best = min(best, abs(delta))
            if delta < 0:
                i += 1
            else:
                j -= 1
        return best
```

时间为 O(n·2^(n/2)) 期望，辅助空间为 O(2^(n/2))。

## 边界与验证

两侧都要保留空集的和零。数组允许负数，排序后的双指针仍然成立。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 双指针 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
