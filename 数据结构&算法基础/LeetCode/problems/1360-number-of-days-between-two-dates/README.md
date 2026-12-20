# 1360. 日期之间隔几天

[力扣中国站原题](https://leetcode.cn/problems/number-of-days-between-two-dates/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

求两个有效公历日期之间相差的整天数。

## 按公历日期序号作差

将固定格式的年月日解析成日期对象，按日历做减法并取天数的绝对值。

## 为什么成立

公历日期对象按连续日序计算差值，跨月、跨年和闰日都包含在日序中。绝对值消除输入先后顺序的影响。

## Python 3 实现

```python
from datetime import date


class Solution:
    def daysBetweenDates(self, date1, date2):
        return abs((date.fromisoformat(date1) - date.fromisoformat(date2)).days)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

同一天相差零天。只处理日期，避免把时区和夏令时引入天数计算。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
