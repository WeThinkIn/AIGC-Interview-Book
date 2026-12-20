# 1819. 序列中不同最大公约数的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-different-subsequences-gcds/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

求全部非空子序列中能出现多少种不同的最大公约数。

## 枚举可能的公约数并合并已有倍数

标记每个出现的值。对候选 d 检查它的所有已出现倍数，累计最大公约数。一旦得到 d 就结束该候选的检查。

## 为什么成立

若某个子序列的最大公约数为 d，其中所有数都是 d 的倍数。加入更多 d 的倍数后，最大公约数既不可能小于 d 也不可能提高，所以检查全部倍数就足够。

## Python 3 实现

```python
from math import gcd


class Solution:
    def countDifferentSubsequenceGCDs(self, nums):
        u = max(nums)
        present = bytearray(u + 1)
        for x in nums:
            present[x] = 1
        ans = 0
        for d in range(1, u + 1):
            if present[d]:
                ans += 1
                continue
            g = 0
            for v in range(2 * d, u + 1, d):
                if present[v]:
                    g = gcd(g, v)
                    if g == d:
                        ans += 1
                        break
        return ans
```

时间为 O(n+U log U) 次枚举，U 为最大值，辅助空间为 O(U)。

## 边界与验证

出现过的值单独成序列一定可行。重复数值不会影响最大公约数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 计数 · 最大公约数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
