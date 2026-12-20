# 2151. 基于陈述统计最多好人数

[力扣中国站原题](https://leetcode.cn/problems/maximum-good-people-based-on-statements/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

好人说的都是真话，坏人的陈述没有约束，求满足证词的最多好人数。

## 预先传播好人证词，再按身份分支剪枝

为每人记录假定他为好人时必须为好和必须为坏的两个集合，沿好人关系传递证词。搜索未定身份，若好坏冲突或人数上界不能改进答案便剪枝。

## 为什么成立

任何被证实为好的人都必须兑现自己的证词，故沿好人关系传播得到的约束是必要的。未决定的人依次分成好坏两支，叶节点已兑现所有好人证词，剪枝只去掉矛盾或不可能更优的分支。

## Python 3 实现

```python
class Solution:
    def maximumGood(self, statements):
        n = len(statements)
        good = [1 << i for i in range(n)]
        bad = [0] * n
        for i, row in enumerate(statements):
            for j, value in enumerate(row):
                if value == 1:
                    good[i] |= 1 << j
                if value == 0:
                    bad[i] |= 1 << j
        for k in range(n):
            for i in range(n):
                if good[i] >> k & 1:
                    good[i] |= good[k]
                    bad[i] |= bad[k]
        best = 0

        def solve(yes, no, free):
            nonlocal best
            if (yes | free).bit_count() <= best:
                return
            if not free:
                best = yes.bit_count()
                return
            bit = free & -free
            i = bit.bit_length() - 1
            pos = yes | good[i]
            neg = no | bad[i]
            if not pos & neg:
                solve(pos, neg, free & ~(pos | neg))
            solve(yes, no | bit, free ^ bit)

        solve(0, 0, (1 << n) - 1)
        return best
```

时间为 O(n² + 2ⁿ)，位集可装入一个整数，辅助空间为 O(n)。

## 边界与验证

坏人可以偶尔说真话，不能反用其证词。未知陈述不引入约束。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 回溯 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
