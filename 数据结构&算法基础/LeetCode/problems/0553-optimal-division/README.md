# 553. 最优除法

[力扣中国站原题](https://leetcode.cn/problems/optimal-division/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/optimal-division/submissions/764054686/)已核对 93/93 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 79.17%。 [查看同语言对比](../../官方判题.md)

给按顺序相除的一组正整数加括号，使表达式的值最大。

## 只给首项之后的连除加括号

第一项保留在最外层，将第二项及其后的所有项按左结合相除，整体作为分母。

## 为什么成立

展开任意括号后，首项必在分子，第二项必在分母，其余每项只能以乘或除出现。题设各数均大于一，把第三项开始的所有数都放进分子就达到上界。

## Python 3 实现

```python
class Solution:
    def optimalDivision(self, nums):
        pieces = list(map(str, nums))
        if len(pieces) <= 2:
            return "/".join(pieces)
        return pieces[0] + "/(" + "/".join(pieces[1:]) + ")"
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

一项或两项时没有需要改变的结合顺序，无须括号。

本地通过 2 组公开输入和 22 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
