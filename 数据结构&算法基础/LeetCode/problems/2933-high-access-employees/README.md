# 2933. 高访问员工

[力扣中国站原题](https://leetcode.cn/problems/high-access-employees/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2901-3000.md)

找出同一天内存在三次访问、最早与最晚访问间隔严格小于一小时的全部人员。

## 按人排序后比较相隔两项的访问时刻

将时分字符串转换为当天经过的分钟数。按人分组后排序，只检查每个连续三元组的首尾差。

## 为什么成立

若任意三次访问能落在同一时间窗内，从其中最早的一次开始取连续三次，末次不会更晚。所以连续三元组的检查已经充分。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def findHighAccessEmployees(self, access_times):
        times = defaultdict(list)
        for name, stamp in access_times:
            times[name].append(int(stamp[:2]) * 60 + int(stamp[2:]))
        out = []
        for name, values in times.items():
            values.sort()
            if any(values[i] - values[i - 2] < 60 for i in range(2, len(values))):
                out.append(name)
        return out
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

恰好六十分钟不符合条件。不能把四位时分直接按十进制相减。

本地通过 3 组公开输入和 87 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
