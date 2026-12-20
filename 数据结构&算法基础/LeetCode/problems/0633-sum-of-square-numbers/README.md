# 633. 平方数之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-square-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/sum-of-square-numbers/submissions/764150261/)已核对 127/127 个用例。运行时间 2 ms，击败 **100.00%**，内存 19.1 MB，击败 61.73%。 [查看同语言对比](../../官方判题.md)

判断非负整数能否写成两个整数的平方和。

## 检查模四余三的质因子指数

先处理零，去掉二的全部因子，再逐个试除奇因子，只跟踪指数的奇偶性。

## 为什么成立

两平方和定理指出，正整数可表示为两个平方之和，当且仅当每个模四余三的质因子都出现偶数次。小因子已经除净，循环结束后剩余部分只能是一或单个质数。

## Python 3 实现

```python
class Solution:
    def judgeSquareSum(self, c):
        if c == 0:
            return True
        while c % 2 == 0:
            c //= 2
        p = 3
        while p * p <= c:
            odd = False
            while c % p == 0:
                c //= p
                odd = not odd
            if odd and p % 4 == 3:
                return False
            p += 2
        return c % 4 != 3
```

时间为 O(√c)，辅助空间为 O(1)。

## 边界与验证

零可以写成两个零的平方和，必须先处理，否则反复除二不会结束。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
