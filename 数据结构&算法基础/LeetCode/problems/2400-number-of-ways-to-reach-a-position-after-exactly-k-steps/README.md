# 2400. 恰好移动 k 步到达某一位置的方法数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-reach-a-position-after-exactly-k-steps/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

在无限数轴上每次向左或向右走一步，求恰好 k 步从起点到终点的不同走法数。

## 由净位移求反向步数并选择其位置

求两点的绝对距离。步数足够且差值为偶数时，反向步数固定为多余步数的一半，直接从全部步数中选择这些反向步的位置。

## 为什么成立

正向步数加反向步数为 k，二者之差为净距离，两式唯一确定各自数量。任意一组反向步位置都给出一种有效顺序，且不同位置集合产生不同走法。

## Python 3 实现

```python
from math import comb


class Solution:
    def numberOfWays(self, startPos, endPos, k):
        delta = abs(endPos - startPos)
        if delta > k or (k - delta) % 2:
            return 0
        return comb(k, (k - delta) // 2) % 1000000007
```

时间为 O(k) 次大整数运算的保守上界，辅助空间为 O(k) 位。

## 边界与验证

起点等于终点时只有偶数步可行。途中允许经过负坐标，不必添加边界约束。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
