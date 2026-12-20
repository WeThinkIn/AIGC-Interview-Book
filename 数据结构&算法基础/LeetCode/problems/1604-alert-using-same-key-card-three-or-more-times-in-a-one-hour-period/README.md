# 1604. 警告一小时内使用相同员工卡大于等于三次的人

[力扣中国站原题](https://leetcode.cn/problems/alert-using-same-key-card-three-or-more-times-in-a-one-hour-period/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

列出同一天内曾在一小时内刷卡至少三次的所有人员，按姓名升序返回。

## 按姓名分组后比较连续三次记录

把时间转成从零点起的分钟数，按姓名分别排序。只需检查相邻三条的首尾跨度。

## 为什么成立

若任意三条记录落在同一小时内，从第一条起取连续三条，其第三条只会更早，仍满足要求。反向显然成立。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def alertNames(self, keyName, keyTime):
        times = defaultdict(list)
        for name, t in zip(keyName, keyTime):
            times[name].append(int(t[:2]) * 60 + int(t[3:]))
        ans = []
        for name, row in times.items():
            if len(row) < 3:
                continue
            row.sort()
            if any(row[i] - row[i - 2] <= 60 for i in range(2, len(row))):
                ans.append(name)
        return sorted(ans)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

恰好相差六十分钟也算。不能把当日晚间与当日凌晨拼成跨日窗口。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
