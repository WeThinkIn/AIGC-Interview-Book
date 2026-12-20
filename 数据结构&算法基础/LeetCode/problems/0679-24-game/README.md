# 679. 24 点游戏

[力扣中国站原题](https://leetcode.cn/problems/24-game/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/24-game/submissions/764152809/)已核对 71/71 个用例。运行时间 71 ms，击败 **20.51%**，内存 20.6 MB，击败 5.13%。 [查看同语言对比](../../官方判题.md)

使用四张数字牌各一次，判断能否通过四则运算得到二十四。

## 用有理数枚举两两合并后的状态

每次选择两个数，把它们替换成一次合法运算的结果。对剩下的有理数排序后作为缓存键，避免对不同计算顺序重复搜索。

## 为什么成立

任意合法表达式的运算树都能找到两个叶子先合并。枚举无序数对并补全减法、除法的两个方向，就能按树自底向上重现任意合法表达式。

## Python 3 实现

```python
from fractions import Fraction
from functools import cache


class Solution:
    def judgePoint24(self, cards):
        @cache
        def possible(state):
            if len(state) == 1:
                return state[0] == 24
            for i, a in enumerate(state):
                for j in range(i):
                    b = state[j]
                    rest = state[:j] + state[j + 1 : i] + state[i + 1 :]
                    options = {a + b, a - b, b - a, a * b}
                    if b:
                        options.add(a / b)
                    if a:
                        options.add(b / a)
                    for x in options:
                        if possible(tuple(sorted(rest + (x,)))):
                            return True
            return False

        return possible(tuple(sorted(map(Fraction, cards))))
```

时间为 O(1)，固定四张牌，辅助空间为 O(1)，固定四张牌。

## 边界与验证

除数不能是零。中途出现负数或分数合法，精确分数可避免浮点误判。

本地通过 2 组公开输入和 20 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
