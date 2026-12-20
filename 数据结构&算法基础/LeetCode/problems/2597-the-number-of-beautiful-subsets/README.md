# 2597. 美丽子集的数目

[力扣中国站原题](https://leetcode.cn/problems/the-number-of-beautiful-subsets/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

计算非空下标子集数量，要求没有任意两个选中数的绝对差恰为 k。

## 从每条差值链的起点做选与不选递推

统计各值频次。从没有前驱的数出发，每次增加 k 形成一条链。当前值不选时可承接前一值的全部方案，选时只能承接前一值未选的方案。

## 为什么成立

冲突只存在于每条链的相邻值之间。相同值的多个下标互不冲突，选择其中非空部分有二的频次次幂减一种可能。不同链独立相乘。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def beautifulSubsets(self, nums, k):
        freq = Counter(nums)
        ans = 1
        for v in freq:
            if v - k in freq:
                continue
            skip, take = 1, 0
            while v in freq:
                skip, take = skip + take, skip * ((1 << freq[v]) - 1)
                v += k
            ans *= skip + take
        return ans - 1
```

时间为 O(n) 期望时间，辅助空间为 O(u)，u 为不同值数。

## 边界与验证

链中断后另起一条链。最后只减去一次所有链都未选择的空集。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
