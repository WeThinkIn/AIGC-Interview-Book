# 1467. 两个盒子中球的颜色数相同的概率

[力扣中国站原题](https://leetcode.cn/problems/probability-of-a-two-boxes-having-the-same-number-of-distinct-balls/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

把所有球等量随机分入两个盒子，求两盒中不同颜色数量相等的概率。

## 按颜色分配数量并累计组合数权重

按颜色决定放入第一盒的球数，状态记录第一盒已有总数与两盒颜色种数之差。分配 i 个同色球的权重为从该颜色所有球里选 i 个的组合数。

## 为什么成立

将球视作可区分个体时，第一盒所有等大小子集等概率。各颜色内部选择相互独立，权重相乘就是对应分配的子集数。最终取球数为一半且色差为零的总权重除以全部子集数。

## Python 3 实现

```python
from collections import defaultdict
from math import comb


class Solution:
    def getProbability(self, balls):
        half = sum(balls) // 2
        dp = {(0, 0): 1}
        for n in balls:
            take = [(i, (i > 0) - (i < n), comb(n, i)) for i in range(n + 1)]
            new = defaultdict(int)
            for (k, d), ways in dp.items():
                for i, delta, c in take:
                    if k + i <= half:
                        new[k + i, d + delta] += ways * c
            dp = new
        return dp[half, 0] / comb(2 * half, half)
```

时间为 O(C²Nb)，C 为颜色数，N 为球数，b 为单色最多球数，辅助空间为 O(CN)。

## 边界与验证

一种颜色全部在一盒才改变色差，两盒都有时色差不变。只在最后相除可以减少浮点误差。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
