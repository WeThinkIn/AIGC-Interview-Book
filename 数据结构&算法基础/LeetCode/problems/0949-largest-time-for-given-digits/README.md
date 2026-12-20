# 949. 给定数字能组成的最大时间

[力扣中国站原题](https://leetcode.cn/problems/largest-time-for-given-digits/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

将四个给定数字各使用一次，拼成二十四小时制的最晚有效时间。

## 枚举四位排列并比较当天分钟数

枚举每个排列，用小时和分钟范围筛选，选取距零点分钟数最大的时间。

## 为什么成立

每个合法时刻都在四位排列中，分钟数与时间先后严格对应，最大值就是所求。

## Python 3 实现

```python
from itertools import permutations


class Solution:
    def largestTimeFromDigits(self, arr):
        best = max(
            (
                h * 600 + i * 60 + j * 10 + k
                for h, i, j, k in permutations(arr)
                if h * 10 + i < 24 and j < 6
            ),
            default=-1,
        )
        if best < 0:
            return ""
        h, m = divmod(best, 60)
        return f"{h:02d}:{m:02d}"
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

无可行排列时返回空串。零点也合法，小时和分钟都要补足两位。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 回溯 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
