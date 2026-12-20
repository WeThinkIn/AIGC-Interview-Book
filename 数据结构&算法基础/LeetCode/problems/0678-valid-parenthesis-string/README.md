# 678. 有效的括号字符串

[力扣中国站原题](https://leetcode.cn/problems/valid-parenthesis-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/valid-parenthesis-string/submissions/764152739/)已核对 85/85 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 47.72%。 [查看同语言对比](../../官方判题.md)

星号可以替代左括号、右括号或空串，判断能否构成合法括号串。

## 维护可能的未闭合括号数区间

每次记录所有合法前缀可能剩余的左括号数的最小值和最大值。星号会把区间两侧各放宽一格，再排除负数。

## 为什么成立

初始可行集合只有零。普通括号平移整个区间，星号提供减一、不变、加一三种相邻结果，合并之后仍没有缺口。结束时只需检查零是否可行。

## Python 3 实现

```python
class Solution:
    def checkValidString(self, s):
        low = high = 0
        for c in s:
            if c == "(":
                low += 1
                high += 1
            elif c == ")":
                low = max(0, low - 1)
                high -= 1
            else:
                low = max(0, low - 1)
                high += 1
            if high < 0:
                return False
        return low == 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

如果最大值变为负数，说明此前已经有无法匹配的右括号，后续字符无法补救。

本地通过 4 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 贪心 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
