# 1096. 花括号展开 II

[力扣中国站原题](https://leetcode.cn/problems/brace-expansion-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

按花括号语法展开字符串表达式，把所有不重复结果按字典序返回。

## 用栈区分花括号内的并集和相邻串拼接

每层同时保存已完成的并集与当前连续拼接的集合。逗号结束当前分支，左括号保存上下文，右括号把子集合与父层当前项做笛卡尔拼接。

## 为什么成立

每层的连续拼接先于并集完成，遇到右括号时该层的所有分支正好覆盖括号表示的字符串集合。逐层返回就实现了规定的优先级。

## Python 3 实现

```python
class Solution:
    def braceExpansionII(self, expression):
        stack = []
        union = set()
        part = {""}
        for ch in expression:
            if ch == "{":
                stack.append((union, part))
                union = set()
                part = {""}
            elif ch == ",":
                union.update(part)
                part = {""}
            elif ch == "}":
                sub = union | part
                union, part = stack.pop()
                part = {a + b for a in part for b in sub}
            else:
                part = {a + ch for a in part}
        return sorted(union | part)
```

时间为 O(W + R log(R+1)·L)，辅助空间为 O(W+L) 上界。

## 边界与验证

空串是拼接的单位元。W 为处理过程中构造或纳入集合的字符串总字符量，R 是最终结果数，L 为表达式长度。展开结果可能随嵌套组合指数增长。

本地通过 2 组公开输入和 74 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 广度优先搜索 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
