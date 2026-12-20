# 1111. 有效括号的嵌套深度

[力扣中国站原题](https://leetcode.cn/problems/maximum-nesting-depth-of-two-valid-parentheses-strings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

把一个合法括号序列分成两个合法子序列，使两者最大嵌套深度中的较大值尽量小。

## 把不同嵌套层按奇偶性分到两组

用当前深度为每对匹配括号编号。左括号先增加深度再记录奇偶性，右括号先记录再减小。

## 为什么成立

同一对括号总在相同深度被记录，因此分组后仍合法。在原序列深度为 D 处，至少一组深度不小于 ⌈D/2⌉。奇偶分配让任意前缀都达到对应的平衡界。

## Python 3 实现

```python
class Solution:
    def maxDepthAfterSplit(self, seq):
        depth = 0
        answer = []
        for c in seq:
            if c == "(":
                depth += 1
                answer.append(depth & 1)
            else:
                answer.append(depth & 1)
                depth -= 1
        return answer
```

时间为 O(n)，辅助空间为 O(1) 不计输出。

## 边界与验证

右括号的处理顺序与左括号相反，否则同一对可能分到不同组。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串 · 括号序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
