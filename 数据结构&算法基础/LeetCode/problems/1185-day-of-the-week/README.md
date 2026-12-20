# 1185. 一周中的第几天

[力扣中国站原题](https://leetcode.cn/problems/day-of-the-week/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

给定有效日期的日、月、年，返回它对应的英文星期名称。

## 按公历日期的星期索引查表

按年、月、日建立日期对象，调用以星期一为零的 weekday，再通过固定英文名称表查询。

## 为什么成立

公历日期到星期的映射由日期库处理跨月与闰年，固定列表顺序与返回索引完全一致。

## Python 3 实现

```python
from datetime import date


class Solution:
    def dayOfTheWeek(self, day, month, year):
        return (
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        )[date(year, month, day).weekday()]
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

参数输入顺序是日、月、年。固定英文表避免系统区域语言影响输出。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
