# 1359. 有效的快递序列数目

[力扣中国站原题](https://leetcode.cn/problems/count-all-valid-pickup-and-delivery-options/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

计算有 n 份订单时，每份取件都早于对应送达的合法事件排列数。

## 在旧序列中插入一对取送事件

加入第 i 份订单时，在最终的 2i 个位置中选两个，较早位置放取件，较晚位置放送达。

## 为什么成立

删除新增订单的两个事件即可唯一还原旧序列。可选位置对数为 i(2i−1)，与此前排列数相乘不会重复或遗漏。

## Python 3 实现

```python
class Solution:
    def countOrders(self, n):
        ans = 1
        for i in range(2, n + 1):
            ans = ans * i * (2 * i - 1) % 1000000007
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

一份订单只有一种顺序。每步乘法后取模即可控制中间数值。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
