# 4073. 统计好字符串数目

[力扣中国站原题](https://leetcode.cn/problems/count-good-strings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4001-4100.md)

只含 a 和 b 的字符串可由奇数长度的单字符段依次拼成，拼接边界字符必须不同。求长度 n 的合法串数。

## 把相同字符段的奇数长度拆分转成斐波那契数

每个极大连续段必须为奇数，首字母有两种选择，之后各段字符交替。将 n 分拆成有序奇数之和的方案数满足斐波那契递推，用快速倍增求第 n 项后乘二。

## 为什么成立

首段长度为一时删去这一段，剩余总长为 n−1。首段至少为三时从该段减去二，得到总长 n−2 的合法拆分。两种变换都可逆，长度一和二的拆分数都为一。

## Python 3 实现

```python
class Solution:
    def countGoodStrings(self, n):
        mod = 1_000_000_007
        a, b = 0, 1
        for i in range(n.bit_length() - 1, -1, -1):
            even = a * (2 * b - a) % mod
            odd = (a * a + b * b) % mod
            if n >> i & 1:
                a, b = odd, (even + odd) % mod
            else:
                a, b = even, odd
        return 2 * a % mod
```

时间为 O(log n)，辅助空间为 O(1) 个模整数。

## 边界与验证

每个字符串按极大连续段唯一分解，不能把不同的拼接括号顺序重复计数。指数可达十的十五次方，需在每步取模。

本地通过 3 组公开输入和 16 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
