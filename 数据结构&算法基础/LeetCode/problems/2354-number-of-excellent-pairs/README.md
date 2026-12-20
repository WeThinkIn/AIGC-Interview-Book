# 2354. 优质数对的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-excellent-pairs/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

两个整数按位或与按位与的置位数之和达到阈值就合格，统计不同的有序数对。

## 按置位个数分组统计有序数对

先将数值去重，再按二进制中一的数量分组。枚举两组，如果置位数相加达到门槛，就累加两组大小的乘积。

## 为什么成立

对任意二进制位，按位或与按位与的两个结果中一的个数，等于输入两个位中一的个数。因此只需知道每个整数自身的置位数。分组后同一对组里的所有数对要么全部合格，要么全部不合格。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def countExcellentPairs(self, nums, k):
        counts = Counter(x.bit_count() for x in set(nums))
        return sum(
            a * b for i, a in counts.items() for j, b in counts.items() if i + j >= k
        )
```

时间为 O(n + B²)，B 为整数的最大位数，辅助空间为 O(n + B)。

## 边界与验证

允许两个值相同，且不同方向独立计数。所以同组使用组大小的平方，无需减去自身。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
