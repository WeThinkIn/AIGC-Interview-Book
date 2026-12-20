# 2418. 按身高排序

[力扣中国站原题](https://leetcode.cn/problems/sort-the-people/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

姓名和身高按下标一一对应，求从高到低排列的姓名列表。

## 按身高和姓名的配对降序排序

将身高与姓名按原始下标配对，按元组降序排列，依次输出其中的姓名。

## 为什么成立

身高是元组的第一比较项，所有身高互不相同，比较顺序完全由身高决定。两项在排序过程中一起移动，姓名与身高不会错位。

## Python 3 实现

```python
class Solution:
    def sortPeople(self, names, heights):
        return [name for _, name in sorted(zip(heights, names), reverse=True)]
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

姓名可以相同，仍要保留每个人。只有一人时顺序自然不变。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
