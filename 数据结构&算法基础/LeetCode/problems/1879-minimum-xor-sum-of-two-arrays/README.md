# 1879. 两个数组最小的异或值之和

[力扣中国站原题](https://leetcode.cn/problems/minimum-xor-sum-of-two-arrays/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

重排第二数组，使两个数组对应元素异或后的总和最小。

## 按第二数组已使用的下标集合做状态压缩

状态掩码中的一表示已选的第二数组下标。若已选 t 项，则枚举其中哪一项与第一数组第 t 项配对，把该对的代价加到去掉这一位的最优值。

## 为什么成立

第一数组顺序固定，使用集合的大小决定要处理的前缀长度。所有合法配对都能按最后使用的下标互斥划分，最小化各类之和就得到本状态最优值。

## Python 3 实现

```python
class Solution:
    def minimumXORSum(self, nums1, nums2):
        n = len(nums1)
        cost = [[x ^ y for y in nums2] for x in nums1]
        dp = [0] * (1 << n)
        for mask in range(1, 1 << n):
            row = cost[mask.bit_count() - 1]
            bits = mask
            best = 1 << 60
            while bits:
                b = bits & -bits
                val = dp[mask ^ b] + row[b.bit_length() - 1]
                if val < best:
                    best = val
                bits -= b
            dp[mask] = best
        return dp[-1]
```

时间为 O(n·2^n)，辅助空间为 O(2^n+n²)。

## 边界与验证

空集代价为零。即使数值相同也需要各自的下标位。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 位掩码

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
