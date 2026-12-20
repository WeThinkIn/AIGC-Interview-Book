# 7. 整数反转

[力扣中国站原题](https://leetcode.cn/problems/reverse-integer/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/reverse-integer/submissions/764033011/)已核对 1046/1046 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 39.71%。 [查看同语言对比](../../官方判题.md)

反转十进制整数的有效数字，结果超出有符号 32 位整数范围时返回 0。

## 在负数范围中逐位反转

始终用非正数累积。对非正的 x 做 divmod(x, −10)，余数落在 −9 到 0，商取反后正好删掉末位。每次乘十之前，先检查已经反转的高位与下一位。

## 为什么成立

负数一侧能容纳最小整数。前缀低于 −214748364 时追加任意一位都会越界，等于该值时再按最终符号把末位限制为 7 或 8。d 是数字位数。

## Python 3 实现

```python
class Solution:
    def reverse(self, x: int) -> int:
        positive = x >= 0
        if positive:
            x = -x
        value = 0
        last = 7 if positive else 8
        while x:
            q, digit = divmod(x, -10)
            if value < -214748364 or (value == -214748364 and digit < -last):
                return 0
            value = value * 10 + digit
            x = -q
        return -value if positive else value
```

时间为 O(d)，辅助空间为 O(1)。

## 边界与验证

直接对 −2147483648 取正绝对值会超出题设范围。120 反转时开始的零不会产生多余位数。

本地通过 3 组公开输入和 109 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
