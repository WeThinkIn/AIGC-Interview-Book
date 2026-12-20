# 1744. 你能在你最喜欢的那天吃到你最喜欢的糖果吗？

[力扣中国站原题](https://leetcode.cn/problems/can-you-eat-your-favorite-candy-on-your-favorite-day/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

规定每天至少吃一颗且按类型顺序吃，判断每次查询能否在指定天吃到目标类型。

## 判断当天可能吃到的糖果编号区间是否相交

按一开始编号，第 d 天可触及的糖果最早为第 d+1 颗，最晚为第 (d+1)cap 颗。用前缀和查出目标类型的首尾编号并比较两个区间。

## 为什么成立

前 d 天的累计量可在 d 到 d·cap 之间连续取值，当天再吃一到 cap 颗，合并覆盖中间全部编号。因此两区间有交集恰好等价于存在合法吃法。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def canEat(self, candiesCount, queries):
        s = list(accumulate(candiesCount, initial=0))
        return [day < s[t + 1] and (day + 1) * cap > s[t] for t, day, cap in queries]
```

时间为 O(n+q)，辅助空间为 O(n)，不计输出。

## 边界与验证

天数从零开始。吃到目标类型的第一颗或最后一颗都算成功。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
