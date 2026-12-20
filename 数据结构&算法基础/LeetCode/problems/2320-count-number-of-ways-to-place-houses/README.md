# 2320. 统计放置房子的方式数

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-ways-to-place-houses/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

街道两边各有 n 块地，同侧相邻地块不能同时盖房，求总方案数。

## 用斐波那契快速倍增计算单侧方案数

单侧若最后一块留空可任意安排前面 n−1 块，盖房则前一块必须空着。由此得到单侧方案是第 n+2 个斐波那契数，使用倍增公式求出后平方。

## 为什么成立

长度零和一分别有一种、两种，与斐波那契初值相符。由加法恒等式可从相邻两项直接得到两倍下标处的相邻两项，逐位处理下标即可。两侧互相独立，最终按乘法原理合并。

## Python 3 实现

```python
class Solution:
    def countHousePlacements(self, n):
        mod = 1000000007
        a, b = 0, 1
        for bit in bin(n + 2)[2:]:
            c = a * (2 * b - a) % mod
            d = (a * a + b * b) % mod
            if bit == "0":
                a, b = c, d
            else:
                a, b = d, (c + d) % mod
        return a * a % mod
```

时间为 O(log(n+1))，辅助空间为 O(log(n+1))，保存二进制数位。

## 边界与验证

相对的地块允许同时盖房。倍增公式中的减法和结果都在指定模数下计算。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
