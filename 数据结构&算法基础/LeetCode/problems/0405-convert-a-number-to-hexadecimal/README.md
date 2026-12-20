# 405. 数字转换为十六进制数

[力扣中国站原题](https://leetcode.cn/problems/convert-a-number-to-hexadecimal/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/convert-a-number-to-hexadecimal/submissions/764048057/)已核对 100/100 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 20.50%。 [查看同语言对比](../../官方判题.md)

把三十二位整数写成没有多余前导零的小写十六进制串，负数按补码表示。

## 按四位一组读取三十二位补码

先截取低三十二位，再用掩码取得最低四位，查表得到对应字符。右移四位后重复，最后反转字符次序。

## 为什么成立

十六进制每位正好表示四个二进制位。每次取得的是当前最低位，右移相当于删除这一位。

## Python 3 实现

```python
class Solution:
    def toHex(self, num):
        if num == 0:
            return "0"
        num &= 0xFFFFFFFF
        digits = "0123456789abcdef"
        seq = []
        while num:
            seq.append(digits[num & 15])
            num >>= 4
        return "".join(reversed(seq))
```

时间为 O(1)，至多八个十六进制位，辅助空间为 O(1)。

## 边界与验证

负数须先限制字长，否则 Python 算术右移会不断补一。零需要单独输出。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
