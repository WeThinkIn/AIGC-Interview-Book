# 2241. 设计一个 ATM 机器

[力扣中国站原题](https://leetcode.cn/problems/design-an-atm-machine/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

实现存款和取款，取款必须优先使用大面额，取款失败时余额不能变化。

## 先按大面额试取，凑齐后再更新库存

数组按面额升序记录张数，存款逐项累加。取款从最大面额向下，先把不超过余额和库存的最多张数写进临时数组，能精确凑齐才扣款。

## 为什么成立

每种面额取多少都由此前剩余金额和库存唯一决定，试取完整复现指定顺序。延迟写回保证失败时不会误扣任何面额。

## Python 3 实现

```python
class ATM:
    def __init__(self):
        self.bills = [0] * 5
        self.values = (20, 50, 100, 200, 500)

    def deposit(self, banknotesCount):
        for i, x in enumerate(banknotesCount):
            self.bills[i] += x

    def withdraw(self, amount):
        use = [0] * 5
        for i in range(4, -1, -1):
            take = min(self.bills[i], amount // self.values[i])
            use[i] = take
            amount -= take * self.values[i]
        if amount:
            return [-1]
        for i, x in enumerate(use):
            self.bills[i] -= x
        return use
```

时间为 每次操作 O(1)，辅助空间为 O(1)。

## 边界与验证

即使存在其他能凑齐的组合，若按大面额优先失败仍须返回只含负一的数组。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 设计 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
