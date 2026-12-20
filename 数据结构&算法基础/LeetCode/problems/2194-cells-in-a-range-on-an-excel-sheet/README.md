# 2194. Excel 表中某个范围内的单元格

[力扣中国站原题](https://leetcode.cn/problems/cells-in-a-range-on-an-excel-sheet/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

给定电子表格的两个对角坐标，按列从左到右、列内从上到下列出单元格。

## 按列优先展开矩形单元格

用列字符的编码作外层循环，用行号作内层循环，分别还原成字符后拼接。

## 为什么成立

行区间与列区间的笛卡尔积恰好覆盖整个矩形。列循环在外层，保证同一列的所有格子连续且行号递增。

## Python 3 实现

```python
class Solution:
    def cellsInRange(self, s):
        return [
            chr(c) + str(r)
            for c in range(ord(s[0]), ord(s[3]) + 1)
            for r in range(int(s[1]), int(s[4]) + 1)
        ]
```

时间为 O(RC)，R、C 分别为行列数，辅助空间为 O(1)，不计返回列表。

## 边界与验证

两端都要包含。题目只给单字母列和一位数行。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
