# 2183. 统计可以被 K 整除的下标对数目

[力扣中国站原题](https://leetcode.cn/problems/count-array-pairs-divisible-by-k/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

统计不同下标组成的无序对，使两个位置上的数相乘后能被 k 整除。

## 按最大公约数压缩后统计可配对的组

把每个值替换成它与 k 的最大公约数并计数。对每组先算组内合法对，再与此前的每一组检查一次整除关系。

## 为什么成立

对一个数约去它和 k 的最大公约数后，另一数只需提供剩余因子。该因子整除 k，因此用另一数与 k 的最大公约数检验也完全等价。

## Python 3 实现

```python
from collections import Counter
from math import gcd


class Solution:
    def countPairs(self, nums, k):
        groups = Counter(gcd(x, k) for x in nums)
        items = list(groups.items())
        ans = 0
        for i, (x, count) in enumerate(items):
            need = k // x
            if x % need == 0:
                ans += count * (count - 1) // 2
            for j in range(i):
                y, c = items[j]
                if y % need == 0:
                    ans += count * c
        return ans
```

时间为 O(n log(k+1) + d²)，d 为出现的公约数种数，辅助空间为 O(d)。

## 边界与验证

同组的合法数对使用组合数，异组用频数相乘。k 为一时所有数都进入同一组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
