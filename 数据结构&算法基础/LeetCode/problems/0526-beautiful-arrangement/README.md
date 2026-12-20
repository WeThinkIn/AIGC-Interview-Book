# 526. 优美的排列

[力扣中国站原题](https://leetcode.cn/problems/beautiful-arrangement/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/beautiful-arrangement/submissions/764053819/)已核对 15/15 个用例。运行时间 2 ms，击败 **100.00%**，内存 19.8 MB，击败 34.83%。 [查看同语言对比](../../官方判题.md)

求每一位的数字与位置至少有一方向可整除的排列数。

## 先选限制最严的位置，再按已用数字记忆化

给每个位置预先生成合法数字位集，按候选数量排序。递归时用已选数字的位数确定下一个位置，只枚举合法且尚未用过的位。

## 为什么成立

填入位置的次序不改变合法排列集合。固定该次序后，已用集合决定还剩哪些数字和位置，因此具有同一集合的前缀可以共用后续计数。

## Python 3 实现

```python
from functools import cache


class Solution:
    def countArrangement(self, n):
        allowed = [
            sum(1 << (x - 1) for x in range(1, n + 1) if x % i == 0 or i % x == 0)
            for i in range(1, n + 1)
        ]
        allowed.sort(key=int.bit_count)

        @cache
        def visit(used):
            if used == (1 << n) - 1:
                return 1
            choices = allowed[used.bit_count()] & ~used
            total = 0
            while choices:
                bit = choices & -choices
                total += visit(used | bit)
                choices ^= bit
            return total

        return visit(0)
```

时间为 O(n² + n·2ⁿ)，辅助空间为 O(2ⁿ)。

## 边界与验证

用两个整除条件的并集，位置和数字相等时只能计一次。

本地通过 2 组公开输入和 8 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
