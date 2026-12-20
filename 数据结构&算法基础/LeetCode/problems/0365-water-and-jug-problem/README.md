# 365. 水壶问题

[力扣中国站原题](https://leetcode.cn/problems/water-and-jug-problem/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/water-and-jug-problem/submissions/764045920/)已核对 32/32 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 96.71%。 [查看同语言对比](../../官方判题.md)

有两只容量固定的水壶，可以装满、倒空或互相倒水，判断能否得到指定总体积。

## 用最大公约数判断能否量取目标水量

先检查两壶总容量上界。每次装满或倒空只能引入两壶容量的整数组合，互倒不改变总水量，因此再检查目标是否为容量最大公约数的倍数。

## 为什么成立

每只壶的水量始终是公约数的倍数。设小壶容量为 a，大壶为 b，反复装满小壶倒向大壶，在大壶装满时清空并继续倒。小壶每次倒空后，大壶中的余量依次为 ka 对 b 的余数，遍历小于 b 的全部公约数倍数。目标等于 b 时装满大壶即可，超过 b 时先在大壶留出目标减 a 的量，再装满小壶。

## Python 3 实现

```python
from math import gcd


class Solution:
    def canMeasureWater(self, x, y, target):
        return target <= x + y and (target == 0 or target % gcd(x, y) == 0)
```

时间为 O(log(min(x,y)+1))，辅助空间为 O(1)。

## 边界与验证

目标为零时两壶直接留空即可。即使能被最大公约数整除，超过总容量仍不可能。

本地通过 1 组公开输入和 1300 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数学 · 最大公约数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
