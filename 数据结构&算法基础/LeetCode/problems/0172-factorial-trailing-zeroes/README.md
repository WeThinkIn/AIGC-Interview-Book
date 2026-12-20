# 172. 阶乘后的零

[力扣中国站原题](https://leetcode.cn/problems/factorial-trailing-zeroes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/factorial-trailing-zeroes/submissions/764039031/)已核对 500/500 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 80.71%。 [查看同语言对比](../../官方判题.md)

计算 n 的阶乘末尾连续的十进制零的个数。

## 按 5 的幂次统计因子

反复将 n 整除以 5，每次把商累加。第 j 次得到的商就是含至少 j 个因子 5 的数的个数。

## 为什么成立

阶乘中的因子 2 至少和因子 5 一样多，能配出几个 10 由因子 5 决定。一个数含有几个 5 就会在相应的几轮里各被统计一次。

## Python 3 实现

```python
class Solution:
    def trailingZeroes(self, n):
        ans = 0
        while n:
            n //= 5
            ans += n
        return ans
```

时间为 O(log₅(n+1))，辅助空间为 O(1)。

## 边界与验证

25 和 125 要贡献多个因子。零的阶乘等于一，结果为零。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
