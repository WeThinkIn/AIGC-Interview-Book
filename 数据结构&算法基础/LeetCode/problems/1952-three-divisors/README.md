# 1952. 三除数

[力扣中国站原题](https://leetcode.cn/problems/three-divisors/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

判断正整数是否恰好有三个正因数。

## 判断是否为质数的平方

取整数平方根，先检查原数是完全平方数且平方根至少为二，再试除判断平方根是否为质数。

## 为什么成立

非平方数的因数会两两配对，因数总数为奇数时必须有平方根这个单独因数。若平方根也是合数还会有其他因数，只有质数平方的因数恰为一、质数本身及其平方。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def isThree(self, n):
        p = isqrt(n)
        return p >= 2 and p * p == n and all(p % i for i in range(2, isqrt(p) + 1))
```

时间为 O(n^(1/4))，辅助空间为 O(1)。

## 边界与验证

一只有一个正因数。用整数平方根避免舍入影响判断。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 枚举 · 数论 · 筛法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
