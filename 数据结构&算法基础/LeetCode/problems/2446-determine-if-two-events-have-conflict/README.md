# 2446. 判断两个事件是否存在冲突

[力扣中国站原题](https://leetcode.cn/problems/determine-if-two-events-have-conflict/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

判断同一天的两场活动在时间上是否发生重叠。

## 比较两个闭时间段的交集边界

取两个开始时刻中较晚者与两个结束时刻中较早者，判断前者是否不晚于后者。

## 为什么成立

共同时间必须落在这两个边界之间。若边界次序正确，较晚的开始时刻本身就同时属于两场活动，否则没有重合。

## Python 3 实现

```python
class Solution:
    def haveConflict(self, event1, event2):
        return max(event1[0], event2[0]) <= min(event1[1], event2[1])
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

时间字符串按固定宽度补零，可直接比较。恰在同一时刻结束与开始也算冲突。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
