# 935. 骑士拨号器

[力扣中国站原题](https://leetcode.cn/problems/knight-dialer/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

按国际象棋骑士的走法在数字键盘上移动，统计可拨出的 n 位数字串数量。

## 按对称位置合并拨号键盘状态

按四个角、数字二和八、数字四和六、数字零分组。每个变量记录组内单个键作为终点的方案数，按可跳入的位置更新。

## 为什么成立

对称键的前驱组及数量完全相同。从各键初始都为一种方案出发，同组键的计数始终相等，最终乘上各组大小即可。

## Python 3 实现

```python
class Solution:
    def knightDialer(self, n):
        if n == 1:
            return 10
        mod = 1000000007
        a, b, c, d = 1, 1, 1, 1
        for _ in range(n - 1):
            a, b, c, d = (b + c) % mod, 2 * a % mod, (2 * a + d) % mod, 2 * c % mod
        return (4 * a + 2 * b + 2 * c + d) % mod
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

数字五没有合法邻居，只在长度为一时计入。每一步都按要求取模。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
