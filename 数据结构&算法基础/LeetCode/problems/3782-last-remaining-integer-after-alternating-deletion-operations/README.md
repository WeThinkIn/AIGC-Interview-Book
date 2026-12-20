# 3782. 交替删除操作后最后剩下的整数

[力扣中国站原题](https://leetcode.cn/problems/last-remaining-integer-after-alternating-deletion-operations/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3701-3800.md)

把一到 n 排成一行，交替从左端、右端开始保留第一个并隔一个删除一个，求最后留下的整数。

## 维护等差序列的首项、间距和剩余长度

每轮后序列依然等差，长度向上折半、间距翻倍。从左开始时首项保留，从右开始且当前长度为偶数时，首项才会被删除。

## 为什么成立

本轮保留的是从扫描起点计数的奇数位置。右起时，原最左端在扫描序列中的编号为当前长度，所以恰好在长度为偶数时向右移一格。

## Python 3 实现

```python
class Solution:
    def lastInteger(self, n):
        first = 1
        gap = 1
        left = True
        while n > 1:
            if not left and n % 2 == 0:
                first += gap
            n = (n + 1) // 2
            gap *= 2
            left = not left
        return first
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

这道题每轮保留扫描到的第一个元素，不能套用先删除首项的另一类消除规则。更新首项要用翻倍前的间距。

本地通过 3 组公开输入和 2000 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

递归 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
