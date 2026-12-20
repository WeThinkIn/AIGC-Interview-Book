# 805. 数组的均值分割

[力扣中国站原题](https://leetcode.cn/problems/split-array-with-same-average/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

判断能否把数组分为两个非空且平均值相同的部分。

## 按子集大小维护可达和位集

约分整体平均数为 base/step，候选子集大小必须为 step 的倍数。只需寻找大小不超过一半的一组，按大小倒序将旧的可达和位集左移并并入当前层。

## 为什么成立

两部分平均数相同当且仅当其中一部分平均数等于整体平均数。元素非负，较小一组的目标总和至多为总和的一半，故可以截去更大的位。倒序更新保证每项只选一次。

## Python 3 实现

```python
from math import gcd


class Solution:
    def splitArraySameAverage(self, nums):
        n = len(nums)
        total = sum(nums)
        g = gcd(total, n)
        if g == 1:
            return False
        base = total // g
        step = n // g
        limit = n // 2
        sums = [1] + [0] * limit
        cap = (1 << (total // 2 + 1)) - 1
        for i, value in enumerate(nums, 1):
            for size in range(min(i, limit), 0, -1):
                sums[size] |= (sums[size - 1] << value) & cap
        for mult in range(1, g // 2 + 1):
            if (sums[mult * step] >> (mult * base)) & 1:
                return True
        return False
```

时间为 O(n²⌈(S+1)/w⌉) 个机器字操作，S 为数组总和，w 为字长，辅助空间为 O(n⌈(S+1)/w⌉) 个机器字。

## 边界与验证

数组仅有一个值时不能分组。总和为零且至少有两个元素时，位集保留的零和状态也能命中。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
