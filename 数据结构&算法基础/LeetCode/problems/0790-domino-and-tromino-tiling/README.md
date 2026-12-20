# 790. 多米诺和托米诺平铺

[力扣中国站原题](https://leetcode.cn/problems/domino-and-tromino-tiling/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

统计用两类拼块铺满两行 n 列矩形的方法数。

## 消去缺角状态后滚动递推

设 f 为完整铺法，g 为最后一列固定缺一角的铺法。按末尾拼块分类有 f(n)=f(n−1)+f(n−2)+2g(n−1)，以及 g(n)=g(n−1)+f(n−2)。

## 为什么成立

将相邻两项完整铺法的公式相减，用缺角递推替换 g 的差，得到 f(n)=2f(n−1)+f(n−3)。因此每轮只需保存前面三项。

## Python 3 实现

```python
class Solution:
    def numTilings(self, n):
        if n <= 2:
            return n
        a, b, c = 1, 1, 2
        for _ in range(3, n + 1):
            a, b, c = b, c, (2 * c + a) % 1000000007
        return c
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空矩形有一种铺法，前两种非空宽度分别有一、两种铺法。每轮都取模。

本地通过 2 组公开输入和 12 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
