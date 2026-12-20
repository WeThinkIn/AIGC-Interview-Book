# LCP 02. 分式化简

[力扣中国站原题](https://leetcode.cn/problems/deep-dark-fraction/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

将非负整数系数组成的连分数还原成最简分子与分母。

## 从末项逆推最简分数

从最后一个系数开始，若后缀已有值 p/q，则加上前一项系数 a 并取后缀倒数，得到 (ap+q)/p。

## 为什么成立

初值使第一次更新产生末项系数除以一。之后分子分母的最大公因数保持不变，因为 gcd(ap+q,p)=gcd(q,p)，因此结果自动为最简。

## Python 3 实现

```python
class Solution:
    def fraction(self, cont):
        p, q = 1, 0
        for a in reversed(cont):
            p, q = a * p + q, p
        return [p, q]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

中间系数允许为零。全程用整数递推，避免浮点舍入误差。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 数论 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
