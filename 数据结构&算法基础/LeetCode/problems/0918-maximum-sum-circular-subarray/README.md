# 918. 环形子数组的最大和

[力扣中国站原题](https://leetcode.cn/problems/maximum-sum-circular-subarray/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

在环形数组中找出元素不重复使用的非空连续子段，求最大和。

## 同步计算最大子段与最小补段

顺序扫描时同时更新以当前元素结尾的最大和、最小和及全局极值。分别考察普通子段与总和减去最小子段的结果。

## 为什么成立

不跨边界的答案由普通最大子段覆盖。跨边界的子段去掉后，中间剩下一段普通子段，减去最小和就能得到最大的补段和。

## Python 3 实现

```python
class Solution:
    def maxSubarraySumCircular(self, nums):
        hi = lo = best = worst = total = nums[0]
        for i in range(1, len(nums)):
            x = nums[i]
            total += x
            hi = x + (hi if hi > 0 else 0)
            lo = x + (lo if lo < 0 else 0)
            if hi > best:
                best = hi
            if lo < worst:
                worst = lo
        return best if best < 0 else max(best, total - worst)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全为负数时不能取空补段，直接返回最大单个数。含零且其余为负时，选择零合法。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 分治 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
