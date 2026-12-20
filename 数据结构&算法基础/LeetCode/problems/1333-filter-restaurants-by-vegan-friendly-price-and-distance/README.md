# 1333. 餐厅过滤器

[力扣中国站原题](https://leetcode.cn/problems/filter-restaurants-by-vegan-friendly-price-and-distance/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按素食、最高价格和最远距离过滤餐厅，再按评分和编号给出顺序。

## 先筛选再按评分和编号降序排列

把素食要求作为标志位的下限，保留价格和距离均不超标的餐厅，按评分与编号组成的二元组降序排列。

## 为什么成立

三个过滤条件的交集正好是所有合法餐厅。二元组比较先看评分，只有同分才比较编号，顺序与要求一致。

## Python 3 实现

```python
class Solution:
    def filterRestaurants(self, restaurants, veganFriendly, maxPrice, maxDistance):
        valid = [
            (score, i)
            for i, score, v, p, d in restaurants
            if v >= veganFriendly and p <= maxPrice and d <= maxDistance
        ]
        valid.sort(reverse=True)
        return [i for _, i in valid]
```

时间为 O(n+r log r)，r 为通过筛选的数量，辅助空间为 O(r)。

## 边界与验证

素食条件为零时两类餐厅都允许。价格和距离刚好等于上限时应当保留。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
