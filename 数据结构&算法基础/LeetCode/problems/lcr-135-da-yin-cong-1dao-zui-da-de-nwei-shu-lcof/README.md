# LCR 135. 报数

[力扣中国站原题](https://leetcode.cn/problems/da-yin-cong-1dao-zui-da-de-nwei-shu-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

按顺序列出从一到不超过给定位数的最大正整数的全部数值。

## 把最大位数换成不包含的右端点

十进制 c 位数的最大值是 10ᶜ−1。取从 1 到 10ᶜ 的左闭右开整数区间，直接生成结果数组。

## 为什么成立

区间中的每个整数都在合法范围内，且相邻项相差一，因而顺序正确，没有遗漏或重复。

## Python 3 实现

```python
class Solution:
    def countNumbers(self, cnt):
        return list(range(1, 10**cnt))
```

时间为 O(10ᶜ) 个整数，辅助空间为 O(1) 不含输出，按题设字长计。

## 边界与验证

要求返回全部整数，输出规模本身就随位数指数增长，不能把生成列表的时间记为常数。

本地通过 1 组公开输入和 4 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
