# 2191. 将杂乱无章的数字排序

[力扣中国站原题](https://leetcode.cn/problems/sort-the-jumbled-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

按指定数位映射后的数值排序，映射值相同时保持原顺序，结果仍输出原来的数。

## 用数字字符映射生成稳定排序键

构造十个数字字符的替换表。每个值先转十进制字符串并逐位映射，转回整数后直接作为稳定排序的键。

## 为什么成立

数位替换不会改变位序，转整数自动消去前导零，所以键等于要求的映射值。稳定排序只依赖该键，保证相等键之间的顺序不变。

## Python 3 实现

```python
class Solution:
    def sortJumbled(self, mapping, nums):
        table = str.maketrans("0123456789", "".join(map(str, mapping)))
        return sorted(nums, key=lambda x: int(str(x).translate(table)))
```

时间为 O(nd + n log n)，d 为最大数位数，辅助空间为 O(n + d)。

## 边界与验证

数字零也有一位，需要参与映射。不能额外用原始数值打破平局。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
