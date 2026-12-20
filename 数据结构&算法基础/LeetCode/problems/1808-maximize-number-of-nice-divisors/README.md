# 1808. 好因子的最大数目

[力扣中国站原题](https://leetcode.cn/problems/maximize-number-of-nice-divisors/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

限制正整数的质因数总次数，求能被它所有不同质因数整除的因子数量最大值。

## 把质因数总次数拆成尽量多的三

若某质因数指数为 e，好因子中该质数可以出现一到 e 次。要最大化各指数之积，将总次数尽量拆成三，余一时把一个三和一合成四。

## 为什么成立

指数至少五时拆出三会增加乘积。指数一与其他项合并更好，四可以看作两个二，三个二换成两个三能使八变九。因此至多保留两个二，剩余全用三。

## Python 3 实现

```python
class Solution:
    def maxNiceDivisors(self, primeFactors):
        if primeFactors <= 3:
            return primeFactors
        q, r = divmod(primeFactors, 3)
        if r == 1:
            q -= 1
            r = 4
        return pow(3, q, 1000000007) * (r or 1) % 1000000007
```

时间为 O(log p)，p 为质因数次数上限，辅助空间为 O(1)。

## 边界与验证

总次数不超过三时直接返回原值。用模幂处理十亿级的指数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

递归 · 数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
