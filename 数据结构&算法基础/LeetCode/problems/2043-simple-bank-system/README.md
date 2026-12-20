# 2043. 简易银行系统

[力扣中国站原题](https://leetcode.cn/problems/simple-bank-system/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

模拟存款、取款和转账，非法账户或余额不足时拒绝操作且不改变余额。

## 在数组中按一开始的账户编号保存余额

数组首位留空，让账户号直接对应数组下标。转账先核验收款账户，再复用取款逻辑检查付款方，成功后直接增加收款余额。

## 为什么成立

存取操作只影响一个有效账户。转账的所有失败条件都在首次扣款前检查，扣款后收款方必然有效，因此失败无副作用，成功时金额守恒。

## Python 3 实现

```python
class Bank:
    def __init__(self, balance):
        self.a = [0] + balance

    def transfer(self, account1, account2, money):
        if not 1 <= account2 < len(self.a) or not self.withdraw(account1, money):
            return False
        self.a[account2] += money
        return True

    def deposit(self, account, money):
        if not 1 <= account < len(self.a):
            return False
        self.a[account] += money
        return True

    def withdraw(self, account, money):
        if not 1 <= account < len(self.a) or self.a[account] < money:
            return False
        self.a[account] -= money
        return True
```

时间为 初始化 O(n)，每次操作 O(1)，辅助空间为 O(n)。

## 边界与验证

同一账户转给自己也要先检查余额。允许金额为零。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
