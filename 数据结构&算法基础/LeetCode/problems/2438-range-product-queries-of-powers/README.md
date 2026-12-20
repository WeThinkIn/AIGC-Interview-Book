# 2438. 二的幂数组中查询范围内的乘积

[力扣中国站原题](https://leetcode.cn/problems/range-product-queries-of-powers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

把整数写成最少数量的二的幂并递增排列，回答多个闭区间内这些幂的乘积模值。

## 将二的幂相乘转成指数前缀和

从低位到高位提取每个置位，累积它的指数。预先计算从零到总指数的全部二次幂模值，每个查询用前缀差直接查表。

## 为什么成立

相同的两项幂可以合成更高一项，因此最短分解必定就是二进制展开。二的幂相乘只需把指数相加，闭区间指数和由两个前缀相减得到。

## Python 3 实现

```python
class Solution:
    def productQueries(self, n, queries):
        prefix = [0]
        while n:
            bit = n & -n
            prefix.append(prefix[-1] + bit.bit_length() - 1)
            n -= bit
        powers = [1]
        for _ in range(prefix[-1]):
            powers.append(powers[-1] * 2 % 1000000007)
        return [powers[prefix[r + 1] - prefix[l]] for l, r in queries]
```

时间为 O(B² + q)，B 为二进制位数，辅助空间为 O(B²)，不计结果数组。

## 边界与验证

若最低位是第一位，指数为零，对乘积贡献一。单点查询与一般区间使用同一公式。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
