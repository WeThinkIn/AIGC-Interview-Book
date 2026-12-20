# 2070. 每一个查询的最大美丽值

[力扣中国站原题](https://leetcode.cn/problems/most-beautiful-item-for-each-query/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

每个预算查询都要求返回不超过该价格的商品中的最大美丽值。

## 按价格递增保存刷新美丽值纪录的商品

按价格排序，只有商品美丽值严格提高时才记录它的价格和得分。对每个预算右二分出可负担的最后一个纪录。

## 为什么成立

美丽值未超过历史最大值的商品总能由价格不高于它且得分更高或相同的商品替代。删去这些候选后，纪录得分严格上升，最右可买的纪录即为答案。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def maximumBeauty(self, items, queries):
        prices = []
        maxima = [0]
        for p, b in sorted(items):
            if b > maxima[-1]:
                prices.append(p)
                maxima.append(b)
        return [maxima[bisect_right(prices, q)] for q in queries]
```

时间为 O(n log n+q log(n+1))，辅助空间为 O(n)，不计输出。

## 边界与验证

同价的多次提升由右二分选最后一次。预算买不起任何商品时使用初值零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
