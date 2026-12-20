# 898. 子数组按位或操作

[力扣中国站原题](https://leetcode.cn/problems/bitwise-ors-of-subarrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

统计所有非空连续子数组的按位或有多少种不同结果。

## 仅保留以当前位置结束的不同按位或值

每个位置将上一轮各结果与当前数按位或，再加入只含当前数的结果。把得到的不同结果加入全局集合。

## 为什么成立

所有以当前位置结尾的连续段，不是单项就是在上一个位置结尾的连续段后追加当前值。逐渐向左延长区间时，每次结果变化至少新增一个置位，因此当前集合至多有 B+1 项。

## Python 3 实现

```python
class Solution:
    def subarrayBitwiseORs(self, arr):
        all_values = set()
        current = set()
        for x in arr:
            current = {x | y for y in current}
            current.add(x)
            all_values.update(current)
        return len(all_values)
```

时间为 O(nB) 期望，B 为整数位数，辅助空间为 O(nB) 最坏，含所有结果集合。

## 边界与验证

相同结果即使来自不同长度的片段，也会在后续追加同一值时继续相同，可以安全去重。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
