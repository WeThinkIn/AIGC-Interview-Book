# 2457. 美丽整数的最小增量

[力扣中国站原题](https://leetcode.cn/problems/minimum-addition-to-make-integer-beautiful/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

求最小非负增量，使加完后的整数各位数字之和不超过上限。

## 逐级向上取整到十的整数次幂倍数

先判断原数，若数位和超标，就依次向上补到十、一百、一千的倍数，每次重新计算数位和，第一次达标即停止。

## 为什么成立

当前较低位都为零时，直到下一个更高位进位前，高位前缀固定，而低位只能从零增加，所以这一区间不可能更早达标。跳到新的整倍数不会漏掉更小的答案。

## Python 3 实现

```python
class Solution:
    def makeIntegerBeautiful(self, n, target):
        x = n
        unit = 1
        while sum(map(int, str(x))) > target:
            unit *= 10
            x = (x + unit - 1) // unit * unit
        return x - n
```

时间为 O(d²)，d 为数位数，辅助空间为 O(d)。

## 边界与验证

已经满足要求时返回零。连续的九可能带来多位进位，直接用算术取整可统一处理。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
