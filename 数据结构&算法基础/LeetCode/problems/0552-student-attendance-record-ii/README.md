# 552. 学生出勤记录 II

[力扣中国站原题](https://leetcode.cn/problems/student-attendance-record-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/student-attendance-record-ii/submissions/764054638/)已核对 59/59 个用例。运行时间 15 ms，击败 **95.65%**，内存 19.1 MB，击败 82.61%。 [查看同语言对比](../../官方判题.md)

统计长度为 n 且符合奖励条件的出勤记录数。

## 六状态转移矩阵快速幂

先按缺勤零次或一次分组，每组再按末尾连续迟到零、一、两天排序。矩阵每行表示下一天进入该状态的来源，使用二进制快速幂推进 n 天。

## 为什么成立

到场会清空连续迟到，迟到只能接在尾部少于两次迟到的状态之后，缺勤只能从未缺勤组转入且清空迟到。三种扩展互斥，矩阵逐步相乘正好计数每种合法记录一次。

## Python 3 实现

```python
class Solution:
    def checkRecord(self, n):
        mod = 10**9 + 7

        def multiply(a, b):
            cols = list(zip(*b))
            return [
                [sum(x * y for x, y in zip(row, col)) % mod for col in cols]
                for row in a
            ]

        step = [
            [1, 1, 1, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
        ]
        v = [[1], [0], [0], [0], [0], [0]]
        while n:
            if n & 1:
                v = multiply(step, v)
            n >>= 1
            if n:
                step = multiply(step, step)
        return sum(row[0] for row in v) % mod
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

初始只有空记录一种，最后把六项求和。中间乘法也要取模。

本地通过 3 组公开输入和 13 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
