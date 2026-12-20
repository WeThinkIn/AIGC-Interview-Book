# 2408. 设计 SQL

[力扣中国站原题](https://leetcode.cn/problems/design-sql/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

设计一个小型表存储，支持插入、删除、查询单元格及按编号导出，删除行后编号不能回收。

## 分表维护自增编号和有序的有效记录

每张表独立维护列数、下一行编号与有序映射。验证通过才分配编号并保存行内容的副本。删除时从映射移除，导出按插入顺序逐行生成带行号的逗号分隔字符串。

## 为什么成立

编号每次成功插入才递增且从不回退，故插入顺序就是编号顺序。映射仅保留有效行，频繁删除时仍可按键定位，导出也无需扫描已经失效的编号。

## Python 3 实现

```python
from collections import OrderedDict


class SQL:
    def __init__(self, names, columns):
        self.width = dict(zip(names, columns))
        self.rows = {name: OrderedDict() for name in names}
        self.next_id = dict.fromkeys(names, 1)

    def ins(self, name, row):
        if self.width.get(name) != len(row):
            return False
        key = self.next_id[name]
        self.rows[name][key] = tuple(row)
        self.next_id[name] = key + 1
        return True

    def rmv(self, name, rowId):
        if name in self.rows:
            self.rows[name].pop(rowId, None)

    def sel(self, name, rowId, columnId):
        row = self.rows.get(name, {}).get(rowId)
        if row is None or not 1 <= columnId <= len(row):
            return "<null>"
        return row[columnId - 1]

    def exp(self, name):
        return [",".join((str(i), *row)) for i, row in self.rows.get(name, {}).items()]
```

时间为 插入 O(c)，删除和查询平均 O(1)，导出 O(L)，L 为导出字符总数，辅助空间为 O(t + S)，t 为表数，S 为存储的行列数据量。

## 边界与验证

单元格列号从一开始。非法表或缺失行的查询返回题目指定的空值标记。删除不存在的行不会改变状态。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
