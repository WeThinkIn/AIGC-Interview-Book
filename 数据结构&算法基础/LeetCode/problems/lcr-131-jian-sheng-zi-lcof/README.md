# LCR 131. 砍竹子 I

[力扣中国站原题](https://leetcode.cn/problems/jian-sheng-zi-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

把正整数长度的竹子至少分为两段，使各段长度乘积最大。

## 尽量切成三段长度单位，余一时改成两个二

长度至少为五时先切出三。余下长度恰为四时保留四或切成两个二。按除以三的余数计算三的数量和最后的乘数。

## 为什么成立

对 x 至少为五，有 3(x−3)>x。长度为一会降低乘积，三个二也不如两个三，因此最优划分只需若干个三和至多两个二。

## Python 3 实现

```python
class Solution:
    def cuttingBamboo(self, bamboo_len):
        if bamboo_len <= 3:
            return bamboo_len - 1
        q, r = divmod(bamboo_len, 3)
        return 3 ** (q - (r == 1)) * (1, 4, 2)[r]
```

时间为 题设整数范围内 O(log n)，辅助空间为 题设范围内 O(1)。

## 边界与验证

长度为二或三时仍必须切一刀，分别返回一和二。不能为追求三而留下单独的一。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
