# 856. 括号的分数

[力扣中国站原题](https://leetcode.cn/problems/score-of-parentheses/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

求合法括号串按拼接相加、包裹翻倍的规则得到的分数。

## 把分数分摊到最内层空括号对

扫描时记录未闭合左括号数量。每当遇到紧邻左括号的右括号，就在退出这一层后加上二的当前深度次方。

## 为什么成立

每个最小括号对基础分为一，外层每包裹一次就乘二。拼接对应相加，因此按最小括号对分别计算贡献就能重建整串分数。

## Python 3 实现

```python
class Solution:
    def scoreOfParentheses(self, s):
        level = score = 0
        for i, c in enumerate(s):
            if c == "(":
                level += 1
            else:
                level -= 1
                if s[i - 1] == "(":
                    score += 1 << level
        return score
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

右括号要先减少深度再计算贡献。合法输入的第一个字符必为左括号。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串 · 括号序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
