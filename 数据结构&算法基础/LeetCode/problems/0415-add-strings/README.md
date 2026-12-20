# 415. 字符串相加

[力扣中国站原题](https://leetcode.cn/problems/add-strings/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/add-strings/submissions/764048591/)已核对 317/317 个用例。运行时间 4 ms，击败 **76.81%**，内存 19.2 MB，击败 65.34%。 [查看同语言对比](../../官方判题.md)

不用大整数转换，把两个非负整数的十进制字符串相加。

## 从个位向左模拟十进制加法

从两串末尾同时向前扫描，把本位两个数字与低位进位相加，除以十的商留给下一位，余数写入结果。

## 为什么成立

任一位的总贡献可唯一拆成一个本位数字与一个高位进位。已输出的低位无需再改动，递推到所有数字和进位都耗尽即可。

## Python 3 实现

```python
class Solution:
    def addStrings(self, num1, num2):
        i, j = len(num1) - 1, len(num2) - 1
        carry = 0
        digits = []
        while i >= 0 or j >= 0 or carry:
            if i >= 0:
                carry += ord(num1[i]) - 48
                i -= 1
            if j >= 0:
                carry += ord(num2[j]) - 48
                j -= 1
            carry, d = divmod(carry, 10)
            digits.append(chr(48 + d))
        return "".join(reversed(digits))
```

时间为 O(m+n)，辅助空间为 O(max(m,n))。

## 边界与验证

两串长度不同，短串用尽后只累加长串。最高位还可能产生一次进位。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
