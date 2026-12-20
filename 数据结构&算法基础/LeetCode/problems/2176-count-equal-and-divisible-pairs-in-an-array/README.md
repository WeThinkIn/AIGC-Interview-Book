# 2176. 统计数组中相等且可以被整除的数对

[力扣中国站原题](https://leetcode.cn/problems/count-equal-and-divisible-pairs-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

统计值相同且下标乘积能被 k 整除的下标对。

## 同值下标按与 k 的最大公约数分组

依次枚举右端点，按数值分表，记录此前下标与 k 的最大公约数分布。对当前下标约去它能提供的因子，只查剩余因子可被覆盖的组。

## 为什么成立

记 d 为 i 与 k 的最大公约数，则 i/d 和 k/d 互质，故 k 整除 ij 等价于 k/d 整除 j。由于 k/d 是 k 的因数，只看 j 与 k 的最大公约数即可。

## Python 3 实现

```python
from collections import defaultdict, Counter
from math import gcd


class Solution:
    def countPairs(self, nums, k):
        seen = defaultdict(Counter)
        ans = 0
        for i, x in enumerate(nums):
            d = gcd(i, k)
            need = k // d
            freq = seen[x]
            ans += sum(c for f, c in freq.items() if f % need == 0)
            freq[d] += 1
        return ans
```

时间为 O(n(τ(k) + log k))，τ(k) 为正因数个数，辅助空间为 O(n)。

## 边界与验证

下标零与 k 的最大公约数为 k。先查询后登记，避免把同一个位置配给自己。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
