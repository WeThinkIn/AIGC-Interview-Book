# 1862. 向下取整数对和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-floored-pairs/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

求所有有序下标对中第一项除以第二项向下取整的总和。

## 统计大于等于分母各倍数的分子个数

先统计频次和前缀计数。对每个分母 d，枚举 d 的正倍数，每到一个倍数就加上不小于它的分子数量，最后乘分母频次。

## 为什么成立

商的整数部分等于不超过分子的正倍数个数。按倍数反过来统计分子，就能将同一分母的所有商一次累加，重复分母按份数贡献。

## Python 3 实现

```python
from collections import Counter
from itertools import accumulate


class Solution:
    def sumOfFlooredPairs(self, nums):
        freq = Counter(nums)
        u = max(nums)
        s = list(accumulate((freq[i] for i in range(1, u + 1)), initial=0))
        ans = 0
        for d, c in freq.items():
            ans += c * sum(len(nums) - s[j - 1] for j in range(d, u + 1, d))
        return ans % 1000000007
```

时间为 O(n+U log U) 期望，U 为最大元素，辅助空间为 O(U)。

## 边界与验证

下标相同的有序对也参与计算。所有输入都为正，无需处理零分母。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 二分查找 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
