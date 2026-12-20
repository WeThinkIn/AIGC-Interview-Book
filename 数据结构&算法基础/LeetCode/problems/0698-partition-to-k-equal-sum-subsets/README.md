# 698. 划分为k个相等的子集

[力扣中国站原题](https://leetcode.cn/problems/partition-to-k-equal-sum-subsets/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/partition-to-k-equal-sum-subsets/submissions/764153923/)已核对 164/164 个用例。运行时间 22 ms，击败 **55.11%**，内存 21.6 MB，击败 20.20%。 [查看同语言对比](../../官方判题.md)

判断所有正整数能否恰好分成 k 个和相同的非空子集。

## 按剩余元素位集装满等和分组

先用总和求目标。从较大值开始装满当前组，记录剩余元素位集和当前组空余容量。相同值只试一次，空组只尝试第一个元素。

## 为什么成立

空组可以与其他组交换编号，故可固定第一项。若一个元素恰好补满当前组，却仍不能完成，则其他补法也不行，因为任意同和组合都可以与这个元素在两组之间对换。剩余位集的元素和也唯一确定空余容量。

## Python 3 实现

```python
from functools import cache


class Solution:
    def canPartitionKSubsets(self, nums, k):
        target, r = divmod(sum(nums), k)
        if r or max(nums) > target:
            return False
        a = sorted(nums, reverse=True)
        full = (1 << len(a)) - 1

        @cache
        def search(mask, room):
            if not mask:
                return True
            last = -1
            choices = mask
            while choices:
                bit = choices & -choices
                choices ^= bit
                x = a[bit.bit_length() - 1]
                if x == last or x > room:
                    continue
                if search(mask ^ bit, room - x or target):
                    return True
                if room == target or x == room:
                    return False
                last = x
            return False

        return search(full, target)
```

时间为 O(n·2ⁿ)，辅助空间为 O(2ⁿ)。

## 边界与验证

元素都是正数，达到目标时立即开始新组。总数无法整除或最大元素超过目标时直接判否。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 记忆化 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
