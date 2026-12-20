# 964. 表示数字的最少运算符

[力扣中国站原题](https://leetcode.cn/problems/least-operators-to-express-number/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

只用同一个数 x 和四则运算，不使用括号，求表示目标正整数的最少运算符。

## 用 x 进制正向累加与进位抵消

从低位起处理 x 进制数字。暂把每个加减项前的连接符也计入，单位一由 x/x 表示，代价二，高次项 xⁱ 代价 i。记录恰好凑出低位与从更高一位向下减去补数的两种最少代价。

## 为什么成立

每个乘除项都是 x 的整数次幂。同次幂异号可抵消，满 x 个同号低位项可换成一个高位项且不更贵，负次幂也能按此方式合并或消去。因此每位只需考虑本位数字及前一位进位，或使用相应补数向上进位。

## Python 3 实现

```python
class Solution:
    def leastOpsExpressTarget(self, x, target):
        target, d = divmod(target, x)
        pos, neg = 2 * d, 2 * (x - d)
        i = 1
        while target:
            target, d = divmod(target, x)
            pos, neg = (
                min(pos + d * i, neg + (d + 1) * i),
                min(pos + (x - d) * i, neg + (x - d - 1) * i),
            )
            i += 1
        return min(pos, neg + i) - 1
```

时间为 O(logₓ(target+1))，辅助空间为 O(1)。

## 边界与验证

最终若选补数方案，还要补一个更高位的正项。可把一个正项排在开头，减去多计的一次连接符。

本地通过 3 组公开输入和 1492 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
