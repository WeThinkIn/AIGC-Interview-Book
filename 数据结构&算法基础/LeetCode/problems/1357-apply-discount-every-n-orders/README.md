# 1357. 每隔 n 个顾客打折

[力扣中国站原题](https://leetcode.cn/problems/apply-discount-every-n-orders/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

对每第 n 位顾客的整笔账单按规定百分比打折。

## 按结账次数触发整单折扣

以商品编号查询单价，逐项累加单价与数量的乘积。用从一开始的订单数取模判断是否打折。

## 为什么成立

顾客编号恰为 n 的倍数时触发优惠。先合计整笔原价再乘应付比例，与对每件商品应用相同比例等价。

## Python 3 实现

```python
class Cashier:
    def __init__(self, n, discount, products, prices):
        self.price = dict(zip(products, prices))
        self.n = n
        self.rate = 100 - discount
        self.count = 0

    def getBill(self, product, amount):
        self.count += 1
        total = sum(self.price[x] * a for x, a in zip(product, amount))
        return total * self.rate / 100 if self.count % self.n == 0 else total
```

时间为 初始化 O(p)，结账期望 O(m)，辅助空间为 O(p)，p 为商品种类，m 为本单项目数。

## 边界与验证

计数单位是顾客。一次购买多个商品也只增加一次，折扣参数代表减免的百分比。

本地通过 1 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
