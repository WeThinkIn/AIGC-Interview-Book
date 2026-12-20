# 1154. 一年中的第几天

[力扣中国站原题](https://leetcode.cn/problems/day-of-the-year/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

求给定公历日期在当年是一年中的第几天。

## 计算日期与年初的天数差

将规范的年月日字符串解析为日期对象，减去当年一月一日得到已经过去的完整天数，再加一。

## 为什么成立

公历日期差计算覆盖各月长度和闰年规则，年初当天与自身的差是零，因此天数编号应从差值加一开始。

## Python 3 实现

```python
from datetime import date as Date


class Solution:
    def dayOfYear(self, date):
        day = Date.fromisoformat(date)
        return (day - Date(day.year, 1, 1)).days + 1
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

跨过二月时需考虑闰年。整百年份只有同时为四百的倍数才是闰年。

本地通过 2 组公开输入和 73 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
