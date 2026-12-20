# 581. 最短无序连续子数组

[力扣中国站原题](https://leetcode.cn/problems/shortest-unsorted-continuous-subarray/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/shortest-unsorted-continuous-subarray/submissions/764148501/)已核对 307/307 个用例。运行时间 8 ms，击败 **75.24%**，内存 20.1 MB，击败 98.46%。 [查看同语言对比](../../官方判题.md)

找只需内部排序就能让整个数组有序的最短连续区间。

## 双向扫描逆序对的最外端点

正向保留最大值，记录最后一个比它小的数。反向保留最小值，记录最左一个比它大的数。

## 为什么成立

所有逆序对的两个端点都必须位于要排序的区间。找到的左右界恰好包含这些端点，区间外没有任何逆序冲突，排好内部便已足够。

## Python 3 实现

```python
class Solution:
    def findUnsortedSubarray(self, nums):
        hi, lo = nums[0], nums[-1]
        end = -1
        start = 0
        for i, x in enumerate(nums):
            if x < hi:
                end = i
            else:
                hi = x
        if end < 0:
            return 0
        for i in range(len(nums) - 1, -1, -1):
            if nums[i] > lo:
                start = i
            else:
                lo = nums[i]
        return end - start + 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相等的值允许相邻。正向扫描没有发现逆序时返回零。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 贪心 · 数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
