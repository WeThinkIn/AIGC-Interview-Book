# 1281. 整数的各位积和之差

[力扣中国站原题](https://leetcode.cn/problems/subtract-the-product-and-sum-of-digits-of-an-integer/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

求正整数各位数字的乘积减去各位数字和的结果。

## 逐位累乘与累加

重复对十做带余除法，把余数乘到累计乘积里并加入累计和，再继续处理商。

## 为什么成立

每次移去一个最低位，每个十进制位对乘积与和各贡献一次，直到没有剩余数位。

## Python 3 实现

```python
class Solution:
    def subtractProductAndSum(self, n):
        prod = 1
        total = 0
        while n:
            n, d = divmod(n, 10)
            prod *= d
            total += d
        return prod - total
```

时间为 O(log(n+1))，辅助空间为 O(1)。

## 边界与验证

含零时乘积为零，但还要继续处理剩余数字对和的贡献。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
