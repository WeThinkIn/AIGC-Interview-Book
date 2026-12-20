# 385. 迷你语法分析器

[力扣中国站原题](https://leetcode.cn/problems/mini-parser/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/mini-parser/submissions/764046896/)已核对 58/58 个用例。运行时间 10 ms，击败 **78.08%**，内存 21.5 MB，击败 63.01%。 [查看同语言对比](../../官方判题.md)

把嵌套整数列表的字符串表示还原为题目提供的 NestedInteger 对象。

## 按方括号维护当前列表，用分隔符结束数字

遇到左括号就创建列表并压栈，栈顶表示当前正在填写的对象。数字只记起点，直到逗号或右括号出现才转成整数。右括号闭合时把完整列表交给父列表。

## 为什么成立

栈中按由外向内的顺序保存所有未闭合列表。每个整数在结束时恰好加入最内层，右括号再结束这一层，因此还原顺序与嵌套关系都不变。h 为嵌套深度。

## Python 3 实现

```python
class Solution:
    def deserialize(self, s):
        if s[0] != "[":
            return NestedInteger(int(s))
        stack = []
        start = None
        for i, ch in enumerate(s):
            if ch == "[":
                stack.append(NestedInteger())
            elif ch in "],":
                if start is not None:
                    stack[-1].add(NestedInteger(int(s[start:i])))
                    start = None
                if ch == "]":
                    root = stack.pop()
                    if stack:
                        stack[-1].add(root)
            elif start is None:
                start = i
        return root
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

单独一个整数没有外层括号，要直接构造整数对象。空列表不产生数字，负号属于紧随其后的数字片段。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 深度优先搜索 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
