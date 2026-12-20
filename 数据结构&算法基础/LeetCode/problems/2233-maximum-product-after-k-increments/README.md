# 2233. K 次增加后的最大乘积

[力扣中国站原题](https://leetcode.cn/problems/maximum-product-after-k-increments/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每步可让一个数加一，最多执行 k 步，求能得到的最大乘积对指定数取模。

## 将最小的一段数批量抬到相近高度

排序后累加前缀和，找到预算足以追平前方所有数的最大前缀。把前缀总量与预算之和均分，余数对应的若干项多一，再乘上后面不变的数。

## 为什么成立

把一次增量从较大项转给较小项，在两项最终相差至少二且较大项可撤回一次增加时，乘积不会减小。反复均衡后，得到的正是被抬高的前缀最多相差一、其余各项保留原值的方案。

## Python 3 实现

```python
class Solution:
    def maximumProduct(self, nums, k):
        nums.sort()
        n = len(nums)
        total = 0
        mod = 1000000007
        for i, x in enumerate(nums):
            if i * x > total + k:
                break
            total += x
        else:
            i = n
        level, extra = divmod(total + k, i)
        ans = pow(level, i - extra, mod) * pow(level + 1, extra, mod) % mod
        for j in range(i, n):
            ans = ans * nums[j] % mod
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)，来自排序。

## 边界与验证

有零时把预算用完仍然不会变差。比较和均分使用真实整数，只有最终乘积才取模。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
