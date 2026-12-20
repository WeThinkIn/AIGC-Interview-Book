# 2488. 统计中位数为 K 的子数组

[力扣中国站原题](https://leetcode.cn/problems/count-subarrays-with-median-k/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

在由一到 n 组成的排列中，求中位数为 k 的连续子数组数量，偶数长度取左中位数。

## 以唯一的 k 为轴统计左右大小平衡量

找到 k 所在下标，把比它大的数计为一、小的计为负一。向左记录各种平衡量的出现次数，再向右枚举并查找能把合计补成零或一的左侧选择数。

## 为什么成立

合格区间必定包含唯一的 k。奇数长度要求较大与较小数量相同，偶数长度取左中位数要求较大数量多一。每个区间都有唯一的左右端点组合，两次查询覆盖这两种互斥情况。

## Python 3 实现

```python
class Solution:
    def countSubarrays(self, nums, k):
        pos = nums.index(k)
        freq = {0: 1}
        balance = 0
        for i in range(pos - 1, -1, -1):
            balance += 1 if nums[i] > k else -1
            freq[balance] = freq.get(balance, 0) + 1
        ans = balance = 0
        for i in range(pos, len(nums)):
            if i != pos:
                balance += 1 if nums[i] > k else -1
            ans += freq.get(-balance, 0) + freq.get(1 - balance, 0)
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

左右都允许不扩展，因此平衡量零的初始计数为一，单独一个 k 也必须计入。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
