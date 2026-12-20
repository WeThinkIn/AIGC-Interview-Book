# LCP 08. 剧情触发时间

[力扣中国站原题](https://leetcode.cn/problems/ju-qing-hong-fa-shi-jian/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

给出三种属性每天的增量，求每个剧情最早在哪一天满足全部要求。

## 对三条累计曲线分别找首次达标日

三种属性都只增不减，分别求前缀和，并在开头保留第零天的零值。每个要求在对应数组中二分查找第一个不小于门槛的位置，取三个位置中的最大者。

## 为什么成立

一项属性首次达标后不会失效。三项全部达标的第一天，正是其中最后一项刚刚达标的那天。n 为天数，q 为剧情数。

## Python 3 实现

```python
from bisect import bisect_left
from itertools import accumulate


class Solution:
    def getTriggerTime(self, increase, requirements):
        c, r, h = [list(accumulate(values, initial=0)) for values in zip(*increase)]
        n = len(increase)
        answer = []
        for x, y, z in requirements:
            day = max(bisect_left(c, x), bisect_left(r, y), bisect_left(h, z))
            answer.append(day if day <= n else -1)
        return answer
```

时间为 O(n+q log(n+1))，辅助空间为 O(n)。

## 边界与验证

门槛全为零时在第零天触发。若某项到最后一天仍未达标，二分得到的位置会超出数组末尾，应返回 −1。

本地通过 3 组公开输入和 150 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
