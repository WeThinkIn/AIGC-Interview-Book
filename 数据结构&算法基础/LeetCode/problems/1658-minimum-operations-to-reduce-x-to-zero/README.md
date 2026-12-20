# 1658. 将 x 减到 0 的最小操作数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-reduce-x-to-zero/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

每次移除首项或末项并从 x 扣掉该值，求令 x 恰好归零的最少次数。

## 改求中间保留区间的最长长度

将两端移除的和为 x 转化成中间留下的和为总和减 x。用正数滑动窗口搜索满足这一条件的最长区间。

## 为什么成立

任意两端删除都唯一留下一个连续中段，反过来也能通过删除中段外的元素得到它。保留长度越大，删除次数越少。正数保证两端指针可以单向移动。

## Python 3 实现

```python
class Solution:
    def minOperations(self, nums, x):
        goal = sum(nums) - x
        if goal < 0:
            return -1
        if goal == 0:
            return len(nums)
        left = total = 0
        best = -1
        for i, v in enumerate(nums):
            total += v
            while total > goal:
                total -= nums[left]
                left += 1
            if total == goal:
                best = max(best, i - left + 1)
        return len(nums) - best if best >= 0 else -1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

目标保留和为零时只能删完。若 x 超过总和，或找不到等和区间，返回负一。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
