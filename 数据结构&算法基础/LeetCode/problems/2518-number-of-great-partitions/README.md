# 2518. 好分区的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-great-partitions/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

将所有数组位置分到两个有顺序的组中，要求两组元素和都至少为 k，求分组方案数。

## 从全部有序分区中减掉一边过小的情况

总和不足两倍门槛时直接无解。否则用一维背包统计和小于 k 的所有下标子集数量，从全部二的 n 次方种分区中减去这个数量的两倍。

## 为什么成立

第一组一旦确定，第二组也随之确定。总和足够大时两组不可能同时小于 k，所以两类不合法分区没有交集且数量相同。倒序更新背包保证每个位置只使用一次。

## Python 3 实现

```python
class Solution:
    def countPartitions(self, nums, k):
        if sum(nums) < 2 * k:
            return 0
        mod = 1000000007
        dp = [0] * k
        dp[0] = 1
        for x in nums:
            for j in range(k - 1, x - 1, -1):
                dp[j] = (dp[j] + dp[j - x]) % mod
        return (pow(2, len(nums), mod) - 2 * sum(dp)) % mod
```

时间为 O(nk)，辅助空间为 O(k)。

## 边界与验证

空集也是不达标的一种。数值重复时不同下标仍代表不同选择，最后的减法要取模。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
