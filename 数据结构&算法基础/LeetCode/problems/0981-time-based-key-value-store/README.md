# 981. 基于时间的键值存储

[力扣中国站原题](https://leetcode.cn/problems/time-based-key-value-store/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

按时间存储同名键的多个版本，查询不晚于指定时间的最新值。

## 按键追加历史值并二分查找生效版本

每个键单独维护递增的时间和值列表，直接在尾部写入。二分查找第一个时间更晚的记录，取其前一项。

## 为什么成立

题目保证所有写入时间严格递增，因此每个子列表也有序。查找结果左边全部生效，其中最后一项的时间最大。

## Python 3 实现

```python
from bisect import bisect_right
from collections import defaultdict


class TimeMap:
    def __init__(self):
        self.history = defaultdict(list)

    def set(self, key, value, timestamp):
        self.history[key].append((timestamp, value))

    def get(self, key, timestamp):
        entries = self.history.get(key)
        if not entries:
            return ""
        i = bisect_right(entries, timestamp, key=lambda row: row[0])
        return entries[i - 1][1] if i else ""
```

时间为 写入均摊 O(1)，查询 O(log(m+1))，按固定键长计，辅助空间为 O(n)。

## 边界与验证

n 为总写入数，m 为当前键的版本数。未知键或早于首个时间时返回空串。

本地通过 1 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 哈希表 · 字符串 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
