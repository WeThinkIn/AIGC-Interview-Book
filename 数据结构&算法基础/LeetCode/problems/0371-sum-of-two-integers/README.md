# 371. 两整数之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-two-integers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/sum-of-two-integers/submissions/764046086/)已核对 31/31 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 14.89%。 [查看同语言对比](../../官方判题.md)

不用加减运算符，求两个有符号整数的和。

## 异或求无进位和，按位与提取进位

异或得到各位相加但不进位的结果，按位与再左移得到待加的进位。每轮都截断到三十二位，直至进位为零。

## 为什么成立

每个二进制位的真实和都等于异或位加上进位贡献。该分解保持模 2³² 的和不变，进位的最低有效位置每轮至少左移一位。

## Python 3 实现

```python
class Solution:
    def getSum(self, a, b):
        mask = 0xFFFFFFFF
        a &= mask
        b &= mask
        while b:
            a, b = (a ^ b) & mask, ((a & b) << 1) & mask
        return a if a <= 0x7FFFFFFF else ~(a ^ mask)
```

时间为 O(w)，w 为整数位宽，辅助空间为 O(1)，按 32 位计。

## 边界与验证

Python 整数没有固定位宽。先用掩码限制宽度，最后按符号位将补码还原为有符号数。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
