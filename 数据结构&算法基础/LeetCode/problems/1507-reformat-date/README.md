# 1507. 转变日期格式

[力扣中国站原题](https://leetcode.cn/problems/reformat-date/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

将英文序数日、月份缩写和年份组成的日期转换成年月日顺序的标准格式。

## 分离日期后缀并按固定月份表转换

按空格分成三项。去掉日期末尾两个字母，再用月份在全年缩写表中的一基位置得到月号。

## 为什么成立

题目给定的四种序数后缀长度都为二，因此截去后均为十进制日数。月份的固定顺序唯一确定对应数值。

## Python 3 实现

```python
class Solution:
    def reformatDate(self, date):
        day, month, year = date.split()
        months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
        return f"{year}-{months.index(month) + 1:02d}-{int(day[:-2]):02d}"
```

时间为 O(1)，日期格式固定，辅助空间为 O(1)。

## 边界与验证

一位月份和日期都要补前导零。十日以上的两位日期无需额外处理。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
