# 1169. 查询无效交易

[力扣中国站原题](https://leetcode.cn/problems/invalid-transactions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

找出金额超过一千或在六十分钟内与同名异城记录同时出现的所有交易。

## 按姓名分组并滑动双向时间窗

记录每笔交易的原始下标，按姓名分组并排序。对当前时间维护前后六十分钟的闭区间，统计窗内每座城市的出现次数。

## 为什么成立

窗口包含全部可能与当前交易冲突的同名记录。记录总数超过当前城市的次数，当且仅当有另一座城市的交易。按原始下标标记能保留重复记录。

## Python 3 实现

```python
from collections import defaultdict, Counter


class Solution:
    def invalidTransactions(self, transactions):
        groups = defaultdict(list)
        bad = bytearray(len(transactions))
        for i, t in enumerate(transactions):
            who, when, cash, city = t.split(",")
            if int(cash) > 1000:
                bad[i] = 1
            groups[who].append((int(when), city, i))
        for rows in groups.values():
            rows.sort()
            a = b = 0
            count = Counter()
            for t, city, i in rows:
                while b < len(rows) and rows[b][0] <= t + 60:
                    count[rows[b][1]] += 1
                    b += 1
                while rows[a][0] < t - 60:
                    count[rows[a][1]] -= 1
                    a += 1
                if b - a > count[city]:
                    bad[i] = 1
        return [v for i, v in enumerate(transactions) if bad[i]]
```

时间为 O(n log n)，按题目固定字段长度计，辅助空间为 O(n)。

## 边界与验证

恰好相隔六十分钟也算冲突。金额恰好一千本身不会导致无效。

本地通过 3 组公开输入和 71 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
