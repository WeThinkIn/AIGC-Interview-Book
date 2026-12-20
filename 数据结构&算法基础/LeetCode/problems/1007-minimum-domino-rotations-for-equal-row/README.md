# 1007. 行相等的最少多米诺旋转

[力扣中国站原题](https://leetcode.cn/problems/minimum-domino-rotations-for-equal-row/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

每张骨牌可以上下互换，求让某一行所有点数相同的最少旋转次数。

## 只枚举首张骨牌的两个点数

让第一张骨牌的两个点数分别作为目标，检查每张牌是否都有这个值，并累计统一上排和下排所需的翻转数。

## 为什么成立

目标必须出现在第一张牌中。确定目标和目标行后，不匹配的位置必须翻转。若两个不同目标都可行，每张牌只能恰含这两种值，对应的两种翻转计数互换。

## Python 3 实现

```python
class Solution:
    def minDominoRotations(self, tops, bottoms):
        n = len(tops)
        for goal in (tops[0], bottoms[0]):
            up = down = 0
            for a, b in zip(tops, bottoms):
                if a != goal and b != goal:
                    break
                up += a != goal
                down += b != goal
            else:
                return min(up, down)
        return -1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

一张牌两端都是目标值时不需旋转。两个候选都遇到缺失就返回负一。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
