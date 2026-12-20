# 43. 字符串相乘

[力扣中国站原题](https://leetcode.cn/problems/multiply-strings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/multiply-strings/submissions/764033996/)已核对 311/311 个用例。运行时间 2 ms，击败 **99.87%**，内存 19.2 MB，击败 33.75%。 [查看同语言对比](../../官方判题.md)

输入为两个非负整数的十进制字符串，不能把整串直接转成整数相乘。

## 以四个十进制数字为一组做竖式乘法

逐字符拆成小端的一万进制块。将第 i 块与第 j 块的乘积加到 i+j 位置，用整除与余数把进位传给下一个块。

## 为什么成立

块下标就是一万的幂次，两个幂相乘时指数相加。每一步将总值分解成低块和进位，数值保持不变。处理完所有交叉乘积就得到完整结果。

## Python 3 实现

```python
class Solution:
    def multiply(self, num1: str, num2: str) -> str:
        if num1 == "0" or num2 == "0":
            return "0"

        def digits(text):
            blocks, value, factor = [], 0, 1
            for ch in reversed(text):
                value += (ord(ch) - 48) * factor
                factor *= 10
                if factor == 10000:
                    blocks.append(value)
                    value, factor = 0, 1
            if factor != 1:
                blocks.append(value)
            return blocks

        a, b = digits(num1), digits(num2)
        result = [0] * (len(a) + len(b))
        for i, x in enumerate(a):
            carry = 0
            for j, y in enumerate(b):
                carry, result[i + j] = divmod(result[i + j] + x * y + carry, 10000)
            result[i + len(b)] = carry
        if not result[-1]:
            result.pop()
        return str(result[-1]) + "".join(f"{x:04d}" for x in reversed(result[:-1]))
```

时间为 O(mn)，辅助空间为 O(m+n)。

## 边界与验证

最高块正常输出，其余块必须补足四位。每次相乘后马上进位，避免用一个大整数保存完整输入。

本地通过 2 组公开输入和 125 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
