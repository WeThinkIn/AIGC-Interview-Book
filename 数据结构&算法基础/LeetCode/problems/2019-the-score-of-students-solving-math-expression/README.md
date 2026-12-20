# 2019. 解出数学表达式的学生分数

[力扣中国站原题](https://leetcode.cn/problems/the-score-of-students-solving-math-expression/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

正确计算加乘表达式，并根据答案是否正确或可由错误运算顺序得到给学生打分。

## 按最后运算符枚举括号顺序并给答案分档

先合并连续乘法项再相加得到正确值。用区间递归枚举每个运算符作为最后一次运算，组合左右可能值并去重。按正确、其他可达、不可达依次计分。

## 为什么成立

任意括号方案都有唯一的最外层分割。加法和正整数乘法不会把大于一千的值降回范围，只有乘零能让它们回到零，所以可将所有超限值统一记为 1001。保留这个标记即可正确处理后续乘零的情况。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def scoreOfStudents(self, s, answers):
        values = list(map(int, s[::2]))
        ops = s[1::2]
        correct = 0
        term = values[0]
        for op, x in zip(ops, values[1:]):
            if op == "*":
                term *= x
            else:
                correct += term
                term = x
        correct += term

        @lru_cache(None)
        def results(l, r):
            if l == r:
                return {values[l]}
            out = set()
            for j in range(l, r):
                right = results(j + 1, r)
                mul = ops[j] == "*"
                for x in results(l, j):
                    for y in right:
                        v = x * y if mul else x + y
                        out.add(v if v <= 1000 else 1001)
            return out

        possible = results(0, len(values) - 1)
        return sum(5 if x == correct else 2 if x in possible else 0 for x in answers)
```

时间为 O(n³V²+q)，n 为数字数，V=1002，辅助空间为 O(n²V)。

## 边界与验证

同一答案可由多种顺序得到，只按最高等级计一次。正确答案优先得五分。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 记忆化 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
