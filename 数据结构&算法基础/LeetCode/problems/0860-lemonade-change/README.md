# 860. 柠檬水找零

[力扣中国站原题](https://leetcode.cn/problems/lemonade-change/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

顾客依次付款且每杯五元，判断能否始终准确找零。

## 找十五元时优先用十元加五元

只维护五元与十元的张数。收到十元必须找一张五元；收到二十元时优先使用一张十元和一张五元，没有十元才改用三张五元。

## 为什么成立

把一张十元换成两张五元不降低未来的找零能力，因为两张五元可以替代十元，也能分开使用。优先花十元能尽量保留更灵活的五元。

## Python 3 实现

```python
class Solution:
    def lemonadeChange(self, bills):
        five = ten = 0
        for paid in bills:
            if paid == 5:
                five += 1
            elif paid == 10:
                five -= 1
                ten += 1
            elif ten:
                ten -= 1
                five -= 1
            else:
                five -= 3
            if five < 0:
                return False
        return True
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

二十元无法用来找零，无需计数。若五元数变为负数就说明当前顾客已经无法找零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
