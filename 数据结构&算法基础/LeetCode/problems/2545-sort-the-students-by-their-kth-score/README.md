# 2545. 根据第 K 场考试的分数排序

[力扣中国站原题](https://leetcode.cn/problems/sort-the-students-by-their-kth-score/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

按第 k 场考试的分数从高到低重新排列学生。

## 以指定列为键对整行排序

指定取第 k 列的函数作为排序键，直接对行引用降序排序。

## 为什么成立

排序键只比较该场成绩，移动整行保证同一学生的其他分数仍与其对应。

## Python 3 实现

```python
from operator import itemgetter


class Solution:
    def sortTheStudents(self, score, k):
        score.sort(key=itemgetter(k), reverse=True)
        return score
```

时间为 O(m log m)，m 为学生数，辅助空间为 O(m)。

## 边界与验证

题目中的列号从零开始。实现会改变传入矩阵的行序。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
