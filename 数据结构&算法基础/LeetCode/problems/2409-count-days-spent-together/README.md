# 2409. 统计共同度过的日子数

[力扣中国站原题](https://leetcode.cn/problems/count-days-spent-together/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

两人分别在给定日期范围内停留，求在一年中共同停留的天数。

## 用较晚到达日和较早离开日求闭区间交集

日期采用补零的月日格式，可以按字典序选较晚到达日和较早离开日。补上同一个平年年份计算天数差，加一后与零取较大值。

## 为什么成立

交集必须同时满足不早于两个到达日、也不晚于两个离开日，因此这两个边界唯一确定共同区间。日期相减可正确计入跨月天数。

## Python 3 实现

```python
from datetime import date


class Solution:
    def countDaysTogether(self, arriveAlice, leaveAlice, arriveBob, leaveBob):
        def day(s):
            return date.fromisoformat("2023-" + s)

        return max(
            0,
            (day(min(leaveAlice, leaveBob)) - day(max(arriveAlice, arriveBob))).days
            + 1,
        )
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

起止两天都算停留，只重合一天时答案为一。题目按平年计算，不能使用闰年二月。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
