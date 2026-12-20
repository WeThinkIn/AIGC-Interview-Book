# 416. 分割等和子集

[中国站原题](https://leetcode.cn/problems/partition-equal-subset-sum/) · 动态规划 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/partition-equal-subset-sum/submissions/764030786/)已核对 150/150 个用例。运行时间 1 ms，击败 **99.41%**，内存 19 MB，击败 93.57%。 [查看同语言对比](../../官方判题.md)

判断一组正整数能否被分成两个元素和相等的子集。

## 用整数的每一位表示一个可达和

总和为奇数直接失败。设目标 T 为总和的一半，初始只有位 0 为一。遇到 x 时，把旧位集合左移 x 位再和原集合按位或，最后仅保留 0 到 T 的位。

## 为什么成立

旧位对应不选 x 的方案，左移位对应恰好加入一次 x 的方案。每轮都从旧集合生成两个分支，不会把同一个数重复使用。因为数为正，超出目标的位不可能再次回落。

## Python 3

```python
class Solution:
    def canPartition(self, nums):
        total = sum(nums)
        if total % 2:
            return False
        target = total // 2
        mask = (1 << (target + 1)) - 1
        reached = 1
        for x in nums:
            reached = (reached | (reached << x)) & mask
            if reached >> target:
                return True
        return False
```

时间为 O(n·⌈T/w⌉) 字操作，辅助空间为 O(⌈T/w⌉) 个机器字。

## 边界与验证

Python 整数支持任意长度，位移不是固定代价。若把每个底层数字块的位数记作 w，工作量随目标的位集合长度增长。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 乘积最大子数组](../0152-maximum-product-subarray/README.md) · [下一题 · 最长有效括号](../0032-longest-valid-parentheses/README.md)
