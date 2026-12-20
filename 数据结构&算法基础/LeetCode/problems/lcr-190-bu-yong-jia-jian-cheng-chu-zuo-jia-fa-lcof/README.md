# LCR 190. 加密运算

[力扣中国站原题](https://leetcode.cn/problems/bu-yong-jia-jian-cheng-chu-zuo-jia-fa-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

不使用四则运算符，求两个有符号整数的和。

## 逐轮合并无进位和与进位位图

异或给出不考虑进位时各位的和，按位与左移一位得到待加入的进位。反复合并至进位为零，并用三十二位掩码限制位宽。

## 为什么成立

每一位的真值表都满足原两数之和等于无进位和再加进位。每轮最低可能进位至少左移一位，最多三十二轮结束。

## Python 3 实现

```python
class Solution:
    def encryptionCalculate(self, dataA, dataB):
        mask = 0xFFFFFFFF
        a, b = dataA & mask, dataB & mask
        while b:
            a, b = (a ^ b) & mask, ((a & b) << 1) & mask
        return a if a <= 0x7FFFFFFF else ~(a ^ mask)
```

时间为 固定 32 位下 O(1)，辅助空间为 O(1)。

## 边界与验证

Python 负整数有无限符号扩展，必须限制位宽。最高位为一时用补码的反向转换还原负数。

本地通过 1 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
