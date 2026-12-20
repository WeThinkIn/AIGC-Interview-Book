# 1276. 不浪费原料的汉堡制作方案

[力扣中国站原题](https://leetcode.cn/problems/number-of-burgers-with-no-waste-of-ingredients/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

两种汉堡各需一片奶酪，分别需四片或两片番茄，求恰好用完原料的两种数量。

## 从全做小汉堡的基准反推大汉堡数

假设全部做成小汉堡，先扣去每片奶酪对应的两片番茄。每改做一个大汉堡就多用两片番茄。

## 为什么成立

汉堡总数由奶酪数唯一确定，因此多出的番茄数除以二唯一决定大汉堡数。必须为非负整数且不超过汉堡总数。

## Python 3 实现

```python
class Solution:
    def numOfBurgers(self, tomatoSlices, cheeseSlices):
        extra = tomatoSlices - 2 * cheeseSlices
        if extra < 0 or extra % 2 or extra > 2 * cheeseSlices:
            return []
        a = extra // 2
        return [a, cheeseSlices - a]
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

两种原料都为零时返回两个零。多出的番茄数为奇数时必无解。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
