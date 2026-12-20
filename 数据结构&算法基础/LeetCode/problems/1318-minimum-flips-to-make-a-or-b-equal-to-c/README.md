# 1318. 或运算的最小翻转次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-flips-to-make-a-or-b-equal-to-c/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

求让 a 或 b 的按位或等于 c 所需的最少单比特翻转次数。

## 按位统计一次和两次翻转

先对所有不相同的结果位各计一次。若该位目标为零且两输入均为一，再补一次。

## 为什么成立

目标为一而两输入为零时只需置一位，目标为零时必须清除全部一位。两个计数正好覆盖各位的最少代价。

## Python 3 实现

```python
class Solution:
    def minFlips(self, a, b, c):
        return ((a | b) ^ c).bit_count() + (a & b & ~c).bit_count()
```

时间为 O(1)，固定字长，辅助空间为 O(1)。

## 边界与验证

两个输入都为一且目标也为一时无需翻转。按位与把取反后的高位限制在输入位宽中。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
