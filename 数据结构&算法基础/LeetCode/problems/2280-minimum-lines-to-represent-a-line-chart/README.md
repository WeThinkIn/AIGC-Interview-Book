# 2280. 表示一个折线图的最少线段数

[力扣中国站原题](https://leetcode.cn/problems/minimum-lines-to-represent-a-line-chart/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

按日期连接报价点，求画出同一条折线需要的最少线段数。

## 比较相邻价格变化的交叉乘积

按日期升序排列，维护上一段的横纵坐标差。新段与上一段的交叉乘积不相等时，说明斜率发生改变，增加线段数。

## 为什么成立

按时间递增时横向距离始终为正，两条连续线段斜率相等恰好等价于交叉乘积相等。相同斜率可以合并，每个斜率变化点则一定需要新线段。

## Python 3 实现

```python
class Solution:
    def minimumLines(self, stockPrices):
        stockPrices.sort()
        n = len(stockPrices)
        if n < 2:
            return 0
        segments = 1
        x, y = stockPrices[0]
        dx, dy = stockPrices[1][0] - x, stockPrices[1][1] - y
        for i in range(2, n):
            x, y = stockPrices[i - 1]
            u, v = stockPrices[i]
            if dx * (v - y) != dy * (u - x):
                segments += 1
            dx, dy = u - x, v - y
        return segments
```

时间为 O(n log n)，辅助空间为 O(n)，来自排序。

## 边界与验证

只有一个点时无需画线。用整数比较能避免大坐标下浮点精度不足。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
