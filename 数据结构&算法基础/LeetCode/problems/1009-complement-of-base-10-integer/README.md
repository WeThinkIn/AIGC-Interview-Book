# 1009. 十进制整数的反码

[力扣中国站原题](https://leetcode.cn/problems/complement-of-base-10-integer/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

把非负整数二进制表示中的每一位取反，不补多余的高位零。

## 只对有效二进制位取异或

根据二进制位数构造等长的全一掩码，再与原数异或。

## 为什么成立

与一异或会翻转该位，与零异或会保留原位。掩码的有效范围恰好覆盖所有需要取反的位置。

## Python 3 实现

```python
class Solution:
    def bitwiseComplement(self, n):
        return n ^ ((1 << max(n.bit_length(), 1)) - 1)
```

时间为 给定整数位宽下 O(1)，辅助空间为 O(1)。

## 边界与验证

零的二进制表示是一位零，而 bit_length 返回零，需要至少保留一位。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
