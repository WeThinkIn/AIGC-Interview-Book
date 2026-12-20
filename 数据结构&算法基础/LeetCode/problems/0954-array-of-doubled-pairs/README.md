# 954. 二倍数对数组

[力扣中国站原题](https://leetcode.cn/problems/array-of-doubled-pairs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

判断数组能否全部划分成后一项是前一项两倍的数对。

## 按绝对值增序配对二倍值

先处理只能互相匹配的零，再按绝对值从小到大扫描 u 种非零值，用当前剩余频次扣除两倍值的频次。

## 为什么成立

最小的剩余非零绝对值不可能再充当另一数的两倍，因此其全部副本都必须和两倍值配对。逐组完成这些强制选择即可。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def canReorderDoubled(self, arr):
        counts = Counter(arr)
        if counts[0] % 2:
            return False
        counts.pop(0, None)
        for x in sorted(counts, key=abs):
            k = counts[x]
            if k > counts[2 * x]:
                return False
            counts[2 * x] -= k
        return True
```

时间为 O(n+u log u)，辅助空间为 O(u)。

## 边界与验证

存在负数时直接按数值排序会先处理较大绝对值，破坏强制选择条件。空数组可以配对。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
