# 2117. 一个区间内所有数乘积的缩写

[力扣中国站原题](https://leetcode.cn/problems/abbreviating-the-product-of-a-range/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

求闭区间所有整数的乘积，移去末尾零后若超过十位，只显示首尾各五位和零的数量。

## 精确计算阶乘商并用整数界限校准首五位

利用两个阶乘中二与五的指数差得到尾零数。直接用大整数除法得到去零的精确乘积，用二进制长度估计十进制位数，再用整数比较修正缩放倍数。

## 为什么成立

每对二与五恰好产生一个因子十，指数差的最小值就是尾零数。缩放校准后整数商至少为一万且小于十万，因此恰好取到开头五位。对十万取余并在左侧补零即可得到末尾五位。

## Python 3 实现

```python
from math import factorial


class Solution:
    def abbreviateProduct(self, left, right):
        def exponent(n, p):
            hits = 0
            while n:
                n //= p
                hits += n
            return hits

        z = min(exponent(right, p) - exponent(left - 1, p) for p in (2, 5))
        x = factorial(right) // (factorial(left - 1) * 10**z)
        if x < 10**10:
            return f"{x}e{z}"
        power = (x.bit_length() - 1) * 30103 // 100000
        scale = 10 ** (power - 4)
        while x < 10000 * scale:
            scale //= 10
        while x >= 100000 * scale:
            scale *= 10
        return f"{x // scale}...{x % 100000:05d}e{z}"
```

时间为 O(B²) 保守位运算上界，B 为右端阶乘的二进制长度，辅助空间为 O(B) 位。

## 边界与验证

区间内二的倍数可能比五的倍数少。只把短整数转成字符串，避免整份超长乘积的十进制转换限制。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
