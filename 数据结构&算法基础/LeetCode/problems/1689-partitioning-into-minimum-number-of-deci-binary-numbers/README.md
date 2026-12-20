# 1689. 十-二进制数的最少数目

[力扣中国站原题](https://leetcode.cn/problems/partitioning-into-minimum-number-of-deci-binary-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

把给定正整数写成若干仅含零和一的十进制正整数之和，求最少项数。

## 最大十进制数位给出最少项数

扫描字符串中的最大数字并将它转成整数。可以把每位数值看作需要填充的单位层数。

## 为什么成立

若项数少于最大数位，则项数至多为八，任一位的各项之和不到十，不会产生进位，也无法凑出最大位。按层构造时，第 i 项只在目标数位至少为 i 的位置写一，恰好使用最大数位那么多项。

## Python 3 实现

```python
class Solution:
    def minPartitions(self, n):
        return int(max(n))
```

时间为 O(L)，L 为输入位数，辅助空间为 O(1)。

## 边界与验证

输入可能非常长，无需把整个十进制串转换为整数。零数位对每一项都贡献零。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
