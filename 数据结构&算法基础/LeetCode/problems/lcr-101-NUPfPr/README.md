# LCR 101. 分割等和子集

[力扣中国站原题](https://leetcode.cn/problems/NUPfPr/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

判断一组正整数能否被分成两个元素和相等的子集。

## 用整数的每一位表示一个可达和

总和为奇数直接失败。设目标 T 为总和的一半，初始只有位 0 为一。遇到 x 时，把旧位集合左移 x 位再和原集合按位或，最后仅保留 0 到 T 的位。

## 为什么成立

旧位对应不选 x 的方案，左移位对应恰好加入一次 x 的方案。每轮都从旧集合生成两个分支，不会把同一个数重复使用。因为数为正，超出目标的位不可能再次回落。

## Python 3 实现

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

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
