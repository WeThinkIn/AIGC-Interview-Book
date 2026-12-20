# 1418. 点菜展示表

[力扣中国站原题](https://leetcode.cn/problems/display-table-of-food-orders-in-a-restaurant/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

按桌号和菜名汇总订单，生成带标题行的展示表。

## 按餐桌和菜名做交叉计数

用每桌独立的计数器统计菜品，同时收集所有菜名。列按菜名字典序排列，行按桌号数值排列。

## 为什么成立

每条订单向唯一的桌号和菜名组合贡献一次，逐格查表就能覆盖所有组合，缺失组合默认数量为零。

## Python 3 实现

```python
from collections import Counter, defaultdict


class Solution:
    def displayTable(self, orders):
        tables = defaultdict(Counter)
        foods = set()
        for _, table, item in orders:
            tables[table][item] += 1
            foods.add(item)
        names = sorted(foods)
        result = [["Table"] + names]
        for table in sorted(tables, key=int):
            result.append([table] + [str(tables[table][x]) for x in names])
        return result
```

时间为 O(n+f log f+t log t+tf) 期望，t 为桌数，f 为菜名数，辅助空间为 O(n)，不含结果。

## 边界与验证

桌号按整数比较，但输出要保留为字符串。重复点单应累计。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
