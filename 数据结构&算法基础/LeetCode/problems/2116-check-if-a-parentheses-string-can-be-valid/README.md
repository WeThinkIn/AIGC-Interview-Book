# 2116. 判断一个括号字符串是否有效

[力扣中国站原题](https://leetcode.cn/problems/check-if-a-parentheses-string-can-be-valid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

部分括号位置锁定，其余可任选左右括号，判断能否组成合法括号串。

## 维护可行括号余额的上下界与奇偶性

扫描前缀，用区间记录可能的未配左括号数量。自由位置让下界减一、上界加一，锁定位置让两界一起增减。上界为负即失败，下界变成负一时上调到一。

## 为什么成立

同长度的所有余额奇偶性一致，合法值在上下界之间以二为步长连续分布。自由位扩展两种选择后仍满足这个性质。最小值为负一时首个非负候选是正一，最后要让零可达。

## Python 3 实现

```python
class Solution:
    def canBeValid(self, s, locked):
        if len(s) % 2:
            return False
        low = high = 0
        for x, b in zip(s, locked):
            if b == "0":
                low -= 1
                high += 1
            elif x == "(":
                low += 1
                high += 1
            else:
                low -= 1
                high -= 1
            if high < 0:
                return False
            if low < 0:
                low = 1
        return low == 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

奇数长度不可能完全配对。每个自由位必须选一个括号，不能直接删去。

本地通过 4 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 字符串 · 括号序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
