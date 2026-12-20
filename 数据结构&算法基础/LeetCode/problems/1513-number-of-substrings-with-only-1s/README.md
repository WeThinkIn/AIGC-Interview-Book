# 1513. 仅含 1 的子串数

[力扣中国站原题](https://leetcode.cn/problems/number-of-substrings-with-only-1s/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

统计只由一组成的非空子串数量，并对指定模数取余。

## 按零切开并累加连续一段的三角数

将字符串按零拆成若干连续一段，每段按长度计算所有内部区间的个数。

## 为什么成立

任何有效子串都不能跨越零。长度为 L 的一段，对应 L 个长度一子串、L−1 个长度二子串，合计 L(L+1)/2。

## Python 3 实现

```python
class Solution:
    def numSub(self, s):
        return sum(len(row) * (len(row) + 1) // 2 for row in s.split("0")) % 1000000007
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相邻的零会产生空段，其贡献正好为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
