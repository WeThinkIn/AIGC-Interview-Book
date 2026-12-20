# 2499. 让数组不相等的最小总代价

[力扣中国站原题](https://leetcode.cn/problems/minimum-total-cost-to-make-arrays-unequal/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

只能交换第一个数组中两个位置的值，代价为两个下标之和，求让对应位置全部不同的最小总代价。

## 先统计冲突位置，再为过半的值补最低成本位置

先把所有相同位置的下标计入成本，统计其中出现最多的值。若它超过一半，就按下标从小到大补入两边均不等于该值、且原本已经不同的位置，直到其数量不再过半。

## 为什么成立

每个冲突位置至少付一次下标代价。若某值过半，容纳它的其他冲突位置不够，每缺一位就需引入两边都不是该值的新位置，从小下标选取代价最低。补够后让过半值与所有其他位置一一交换即可。无过半值且冲突数为偶数时，按值排序后将前半与后半对应交换。奇数时留下三个不同值，其余照常配对。若零号位置冲突，让它参与这三项的轮换，否则从三者里取一个与零号位置两边的值都不同的数同它交换，另两项互换。零号位置不会增加费用。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minimumTotalCost(self, nums1, nums2):
        same = Counter()
        cost = count = 0
        for i, (x, y) in enumerate(zip(nums1, nums2)):
            if x == y:
                same[x] += 1
                count += 1
                cost += i
        if not count:
            return 0
        dominant, freq = same.most_common(1)[0]
        need = 2 * freq - count
        if need <= 0:
            return cost
        for i, (x, y) in enumerate(zip(nums1, nums2)):
            if x != y and x != dominant and y != dominant:
                cost += i
                need -= 1
                if not need:
                    return cost
        return -1
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

下标零代价为零但仍可参与交换。没有冲突时直接返回零，可用的补充位置不够则无解。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
