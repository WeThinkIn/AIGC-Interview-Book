# 2610. 转换二维数组

[力扣中国站原题](https://leetcode.cn/problems/convert-an-array-into-a-2d-array-with-conditions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2601-2700.md)

把一维数组的所有元素分到若干行，使每行内部没有重复值，且总行数最少。

## 按每个值出现的次序分配行号

记录每个值此前出现了多少次。它的第 i 次出现放入第 i 行，需要时再新建一行。

## 为什么成立

同一值的不同出现落在不同的行中。使用的行数正好是最高出现次数，而该值的所有出现必须分开，这就是行数下界。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findMatrix(self, nums):
        seen = Counter()
        rows = []
        for x in nums:
            i = seen[x]
            if i == len(rows):
                rows.append([])
            rows[i].append(x)
            seen[x] += 1
        return rows
```

时间为 期望 O(n)，辅助空间为 O(u) 不计输出。

## 边界与验证

只需保存各值的出现次数，无需逐行查找空位。u 为不同值的数量。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
