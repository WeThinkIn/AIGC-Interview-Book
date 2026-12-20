# 50. Pow(x, n)

[力扣中国站原题](https://leetcode.cn/problems/powx-n/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/powx-n/submissions/764034676/)已核对 309/309 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.4 MB，击败 13.32%。 [查看同语言对比](../../官方判题.md)

计算浮点底数的整数次幂，指数可以为负数。

## 二进制快速幂与大指数的舍入误差

普通指数按二进制位逐次平方，只把选中的幂乘入结果。指数绝对值达到 65536 时，改用 exp(n × log(|x|)) 求绝对值，再根据底数符号和指数奇偶性恢复符号。此阈值用于控制浮点误差。

## 为什么成立

指数每次右移一位，底数平方，使当前底数对应下一位的权值。对于非零底数，取绝对值后幂运算也等价于对数乘以指数再取指数函数。后者能避免接近 1 的底数先取倒数再反复平方时将早期舍入误差放大。

## Python 3 实现

```python
from math import exp, log


class Solution:
    def myPow(self, x: float, n: int) -> float:
        if n == 0:
            return 1.0
        if x == 0:
            return 0.0
        if abs(n) >= 65536:
            magnitude = exp(n * log(abs(x)))
            return -magnitude if x < 0 and n & 1 else magnitude

        if n < 0:
            x, n = 1.0 / x, -n
        value = 1.0
        while n:
            if n & 1:
                value *= x
            n >>= 1
            if n:
                x *= x
        return value
```

时间为 O(log(1+|n|) + 1)，按双精度运算计，辅助空间为 O(1)。

## 边界与验证

先处理零次幂和零底数，避免对零取对数。底数接近 −1 且指数绝对值达十亿时，微小舍入误差也可能改变第五位小数。负底数的奇数次幂须保留负号。

本地通过 3 组公开输入和 115 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

递归 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
