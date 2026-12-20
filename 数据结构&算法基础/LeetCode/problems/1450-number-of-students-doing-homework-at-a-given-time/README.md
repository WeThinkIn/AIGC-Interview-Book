# 1450. 在既定时间做作业的学生人数

[力扣中国站原题](https://leetcode.cn/problems/number-of-students-doing-homework-at-a-given-time/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

统计指定时刻正在做作业的学生人数。

## 检查查询点是否位于闭区间中

按下标配对起止时间，逐项判断查询时刻是否落在两端之间，并累计成立的次数。

## 为什么成立

一名学生在且仅在开始时刻不晚于查询且结束时刻不早于查询时计入。每个区间恰好计算一次。

## Python 3 实现

```python
class Solution:
    def busyStudent(self, startTime, endTime, queryTime):
        return sum(l <= queryTime <= r for l, r in zip(startTime, endTime))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

开始和结束时刻都包含在有效区间内。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
