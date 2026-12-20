# 2347. 最好的扑克手牌

[力扣中国站原题](https://leetcode.cn/problems/best-poker-hand/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

从五张牌能组成的题面四类牌型中选出优先级最高的一类。

## 先看花色，再看点数的最大频数

先判断花色是否一致，否则统计点数出现次数的最大值，依次匹配三条、对子和高牌。

## 为什么成立

题目仅定义四档牌型，同花优先级最高。排除同花后，是否存在至少三张或两张同点数牌，都能由最大频数唯一判定。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def bestHand(self, ranks, suits):
        if len(set(suits)) == 1:
            return "Flush"
        largest = max(Counter(ranks).values())
        if largest >= 3:
            return "Three of a Kind"
        if largest == 2:
            return "Pair"
        return "High Card"
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

四张同点数也满足至少三张的条件，出现两对时仍返回对子。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
