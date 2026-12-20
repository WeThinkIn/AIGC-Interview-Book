# 2572. 无平方子集计数

[力扣中国站原题](https://leetcode.cn/problems/count-the-number-of-square-free-subsets/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

统计乘积没有平方因子的非空下标子集数。

## 枚举互斥质因子的子掩码

排除自身含平方因子的数，用十位掩码记录已选质因子。相同的非一数至多选一次，枚举与其掩码不相交的旧状态，加上按出现次数加权的方案数。

## 为什么成立

无平方恰好要求每一质因子至多出现一次。更新的目标状态带有新质因子，不在本轮枚举的来源内，因此可以原地累加。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def squareFreeSubsets(self, nums):
        mod = 1000000007
        cnt = Counter(nums)
        dp = [0] * 1024
        dp[0] = pow(2, cnt.pop(1, 0), mod)
        for v, c in cnt.items():
            if any(v % q == 0 for q in (4, 9, 25)):
                continue
            mask = 0
            for j, p in enumerate((2, 3, 5, 7, 11, 13, 17, 19, 23, 29)):
                if v % p == 0:
                    mask |= 1 << j
            avail = 1023 ^ mask
            s = avail
            while True:
                dp[s | mask] = (dp[s | mask] + dp[s] * c) % mod
                if s == 0:
                    break
                s = (s - 1) & avail
        return (sum(dp) - 1) % mod
```

时间为 O(n+u·2¹⁰)，u 为不同数字个数，辅助空间为 O(2¹⁰+u)。

## 边界与验证

每个一都能独立选或不选，先将相应倍数写入空掩码，最后只减去一次空集。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
