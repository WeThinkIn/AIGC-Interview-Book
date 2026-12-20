# 1004. 最大连续1的个数 III

[力扣中国站原题](https://leetcode.cn/problems/max-consecutive-ones-iii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

最多把 k 个零改为一，求能够得到的最长连续一的长度。

## 固定已取得的最大窗口长度

用剩余可翻转数记录当前窗口中零的数量。每次向右加入一个值，若已超额，就将左端恰好右移一格。

## 为什么成立

加入新元素后，最优长度最多增长一。只有这个更长的窗口合法时才增长，否则维持此前的最佳长度，等待后面出现新的合法窗口。

## Python 3 实现

```python
class Solution:
    def longestOnes(self, nums, k):
        left = 0
        for v in nums:
            if v == 0:
                k -= 1
            if k < 0:
                if nums[left] == 0:
                    k += 1
                left += 1
        return len(nums) - left
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

窗口可能暂时含有过多的零，但这个长度已由之前的合法窗口取得。要求返回具体区间时需要另存实现该长度的位置。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
