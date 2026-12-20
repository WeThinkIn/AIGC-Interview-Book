# 1630. 等差子数组

[力扣中国站原题](https://leetcode.cn/problems/arithmetic-subarrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

判断每个给定子数组能否经重排变成等差数列。

## 按区间极值反推等差数列的公差

截取区间，先处理所有值相同的情况。其余从极差求候选公差，检查整除性、元素唯一性以及每个值是否对齐。

## 为什么成立

升序等差数列的首尾差必为间隔数乘公差。非零公差时共有 L 个不同合法位置，L 个互异且对齐的值恰好占满它们。

## Python 3 实现

```python
class Solution:
    def checkArithmeticSubarrays(self, nums, l, r):
        def valid(a, b):
            row = nums[a : b + 1]
            low, high = min(row), max(row)
            if low == high:
                return True
            gap, rem = divmod(high - low, b - a)
            return (
                not rem
                and len(set(row)) == len(row)
                and all((x - low) % gap == 0 for x in row)
            )

        return [valid(a, b) for a, b in zip(l, r)]
```

时间为 O(ΣL) 期望，L 为各次查询长度，辅助空间为 O(max L)，不含输出。

## 边界与验证

长度至少为二。全相同的区间合法，需要在计算余数前避免公差为零。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
