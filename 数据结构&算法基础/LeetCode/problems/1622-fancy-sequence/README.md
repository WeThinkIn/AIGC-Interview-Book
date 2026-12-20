# 1622. 奇妙序列

[力扣中国站原题](https://leetcode.cn/problems/fancy-sequence/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

维护可追加的序列，支持对现有所有值统一加、统一乘，并查询指定下标的当前值。

## 用全局仿射变换延迟更新序列

保存乘数、常数和乘数的模逆。已有值由底层数乘当前系数再加偏移得到，新值先执行逆变换再存入，保证它不受过去操作的影响。

## 为什么成立

仿射变换与加法、乘法复合后仍是仿射变换。追加时存入的逆像再套当前变换恰好还原新值。题目乘数介于一和一百，均与素数模数互质，可逆。

## Python 3 实现

```python
class Fancy:
    MOD = 1000000007

    def __init__(self):
        self.values = []
        self.factor = 1
        self.inv = 1
        self.shift = 0
        self.cache = {}

    def append(self, val):
        self.values.append((val - self.shift) * self.inv % self.MOD)

    def addAll(self, inc):
        self.shift = (self.shift + inc) % self.MOD

    def multAll(self, m):
        if m not in self.cache:
            self.cache[m] = pow(m, -1, self.MOD)
        self.factor = self.factor * m % self.MOD
        self.inv = self.inv * self.cache[m] % self.MOD
        self.shift = self.shift * m % self.MOD

    def getIndex(self, idx):
        if idx >= len(self.values):
            return -1
        return (self.values[idx] * self.factor + self.shift) % self.MOD
```

时间为 固定模数下各操作均摊 O(1)，新乘数首次求逆 O(log M)，辅助空间为 O(n+100)。

## 边界与验证

越界查询返回负一。乘法还要更新历史加法形成的偏移。乘数若允许为零则需要另一套处理。

本地通过 1 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 线段树 · 数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
