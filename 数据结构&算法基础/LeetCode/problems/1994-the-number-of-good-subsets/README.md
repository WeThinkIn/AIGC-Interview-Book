# 1994. 好子集的数目

[力扣中国站原题](https://leetcode.cn/problems/the-number-of-good-subsets/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

求乘积为一个或多个互异质数之积的非空下标子集数量。

## 枚举互不相交的质因子掩码并单独处理一

排除含平方因子的数，将其余大于一的值映射为质因子集合。只枚举和当前掩码不相交的已有状态，从相同值的多个副本中任选一个，最后为每个一独立选择取舍。

## 为什么成立

同一质因子只能出现一次，合法扩展恰好要求两个掩码无交。更新后的状态都含当前质因子，本轮不会再被当作来源。非零掩码保证至少有一个质因子。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def numberOfGoodSubsets(self, nums):
        freq = Counter(nums)
        primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
        dp = [0] * 1024
        dp[0] = 1
        mod = 1000000007
        for x, c in freq.items():
            if x == 1 or x % 4 == 0 or x % 9 == 0 or x % 25 == 0:
                continue
            mask = sum(1 << i for i, p in enumerate(primes) if x % p == 0)
            allowed = 1023 ^ mask
            s = allowed
            while True:
                dp[s | mask] = (dp[s | mask] + dp[s] * c) % mod
                if not s:
                    break
                s = (s - 1) & allowed
        return sum(dp[1:]) * pow(2, freq[1], mod) % mod
```

时间为 O(n+U·2^P)，U=30，P=10，辅助空间为 O(2^P+U)。

## 边界与验证

三十以内可能的质数平方只有四、九、二十五。仅由一组成的子集不能计入。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
