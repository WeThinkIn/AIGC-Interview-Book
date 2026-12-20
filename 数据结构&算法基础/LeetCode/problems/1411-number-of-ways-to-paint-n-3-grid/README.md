# 1411. 给 N x 3 网格图涂色的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-paint-n-3-grid/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

统计给 n 行三列网格用三色涂色且共边格不同色的方案数。

## 按首尾颜色关系分类并快速幂推进

合法行分为 ABA 型和 ABC 型，各有六种。由 ABA 出发，下一行两类分别有三种和两种选择，由 ABC 出发各有两种。用二阶转移矩阵快速幂处理剩余行。

## 为什么成立

同类行只差颜色重命名，后继数量一致。固定一行后逐列排除上方和左方所用颜色即可得到四个转移次数。乘矩阵每次恰好追加一行。

## Python 3 实现

```python
class Solution:
    def numOfWays(self, n):
        p = 1000000007
        x = y = 6
        a, b, c, d = 3, 2, 2, 2
        n -= 1
        while n:
            if n & 1:
                x, y = (a * x + b * y) % p, (c * x + d * y) % p
            a, b, c, d = (
                (a * a + b * c) % p,
                b * (a + d) % p,
                c * (a + d) % p,
                (b * c + d * d) % p,
            )
            n >>= 1
        return (x + y) % p
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

第一行已初始化，只需推进 n−1 次。两类最终数量都要计入。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划 · 图的着色

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
