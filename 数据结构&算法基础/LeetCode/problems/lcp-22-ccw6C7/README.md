# LCP 22. 黑白方格画

[力扣中国站原题](https://leetcode.cn/problems/ccw6C7/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

选择若干整行和整列涂黑，求黑格恰有 k 个的不同图案数。

## 枚举整行数并反求整列数

若先涂 r 行，已经有 nr 个黑格，每增加一列只能再贡献 n−r 个。检查剩余数能否整除，再将行列选择数相乘。

## 为什么成立

只要存在白格，就能由最终图案唯一恢复所涂的整行和整列。不同选择不会产生同一图案，故组合数可直接累加。

## Python 3 实现

```python
from math import comb


class Solution:
    def paintingPlan(self, n, k):
        if k == n * n:
            return 1
        total = 0
        for rows in range(n):
            rest = k - n * rows
            if rest < 0:
                break
            cols, extra = divmod(rest, n - rows)
            if not extra:
                total += comb(n, rows) * comb(n, cols)
        return total
```

时间为 O(n)，n 不超过六，辅助空间为 O(1)。

## 边界与验证

全部涂黑时多种选择对应同一个图案，直接返回一。零黑格也只有一种。

本地通过 3 组公开输入和 34 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
