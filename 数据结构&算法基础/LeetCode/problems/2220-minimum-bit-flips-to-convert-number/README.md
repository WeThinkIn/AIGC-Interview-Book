# 2220. 转换数字的最少位翻转次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-bit-flips-to-convert-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每次可以翻转整数的一个二进制位，求从起始值变为目标值的最少次数。

## 异或统计不同的二进制位

对两个数做按位异或，计算结果中一的数量。

## 为什么成立

不同的每一位都至少需要一次翻转，相同位无需操作。逐一翻转所有不同位即可达到这个下界，异或结果恰好标记这些位。

## Python 3 实现

```python
class Solution:
    def minBitFlips(self, start, goal):
        return (start ^ goal).bit_count()
```

时间为 O(1)，题目使用定长整数，辅助空间为 O(1)。

## 边界与验证

位数不同时较短的数在高位视为补零。相等时无需操作。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
