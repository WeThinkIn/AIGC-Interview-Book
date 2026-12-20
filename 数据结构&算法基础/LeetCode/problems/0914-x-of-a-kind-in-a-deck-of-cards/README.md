# 914. 卡牌分组

[力扣中国站原题](https://leetcode.cn/problems/x-of-a-kind-in-a-deck-of-cards/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

判断能否将所有牌分成等大的同值小组，每组至少两张。

## 求各牌面出现次数的最大公约数

统计 u 种牌面的出现次数，再判断这些次数的最大公约数是否至少为二。

## 为什么成立

合法组大小必须整除每个频次。反过来，任一大于一的公因数都能将各牌面独立分组。

## Python 3 实现

```python
from collections import Counter
from math import gcd


class Solution:
    def hasGroupsSizeX(self, deck):
        return gcd(*Counter(deck).values()) >= 2
```

时间为 O(n+u log n)，辅助空间为 O(u)。

## 边界与验证

出现过一次的牌会使公约数变为一。只有一种牌时，频次本身就是公约数。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
