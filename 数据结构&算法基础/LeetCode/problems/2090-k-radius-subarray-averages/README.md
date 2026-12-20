# 2090. 半径为 k 的子数组平均值

[力扣中国站原题](https://leetcode.cn/problems/k-radius-subarray-averages/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

对每个位置求左右半径为 k 的完整窗口平均值，窗口越界时写负一。

## 用定长滚动和计算每个合法中心的平均值

先把结果置为负一，逐个加入右端值，并在窗口超长时减去刚离开的左端。窗口满时将整数平均数写到右端减 k 的位置。

## 为什么成立

每步加入和移除恰好保持最近 2k+1 个值的总和。每个完整窗口与它的中心一一对应，未写入的位置自然是无法组成完整窗口的边缘。

## Python 3 实现

```python
class Solution:
    def getAverages(self, nums, k):
        n = len(nums)
        ans = [-1] * n
        width = 2 * k + 1
        if width > n:
            return ans
        s = 0
        for i, x in enumerate(nums):
            s += x
            if i >= width:
                s -= nums[i - width]
            if i >= width - 1:
                ans[i - k] = s // width
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

输入均非负，整除与向零截断一致。半径为零时每个数就是自身的平均值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
