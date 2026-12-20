# 1352. 最后 K 个数的乘积

[力扣中国站原题](https://leetcode.cn/problems/product-of-the-last-k-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

支持在数据流末尾加入一个数和查询最后 k 个数的乘积。

## 遇零重置连续非零段的前缀积

仅保留最近一个零后不断累积的前缀积，以一开头。查询若跨过零就返回零，否则用末项除以区间前的前缀积。

## 为什么成立

任何包含零的区间乘积为零，不再需要此前信息。非零段的前缀积均可作除数，约掉共同前缀就留下恰好 k 项。

## Python 3 实现

```python
class ProductOfNumbers:
    def __init__(self):
        self.p = [1]

    def add(self, num):
        if num:
            self.p.append(self.p[-1] * num)
        else:
            self.p = [1]

    def getProduct(self, k):
        if k >= len(self.p):
            return 0
        return self.p[-1] // self.p[-1 - k]
```

时间为 追加均摊 O(1)，查询 O(1)，辅助空间为 O(n)。

## 边界与验证

列表长度比非零段多一，注意跨零条件中的等号。重置时释放旧列表的总成本可分摊给此前各次插入。

本地通过 1 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 数学 · 数据流

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
