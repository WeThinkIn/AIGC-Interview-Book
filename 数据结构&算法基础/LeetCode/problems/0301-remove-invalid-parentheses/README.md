# 301. 删除无效的括号

[力扣中国站原题](https://leetcode.cn/problems/remove-invalid-parentheses/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/remove-invalid-parentheses/submissions/764043869/)已核对 129/129 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 98.32%。 [查看同语言对比](../../官方判题.md)

最少删除一些括号，使字符串中的括号合法，返回所有不同结果。

## 正反两次扫描修复失衡前缀

从左向右扫描到第一个右括号过多的位置，只尝试删除此前的一个右括号。修完所有前缀后，翻转字符串并交换括号角色，再处理多余的左括号。

## 为什么成立

失衡前缀必然要删一个右括号，枚举所有可删位置不会丢失最优解。每次只修复一个必要的缺口，反向也只删不可匹配的左括号，所以删除数最少。

## Python 3 实现

```python
class Solution:
    def removeInvalidParentheses(self, s):
        out = []

        def trim(text, start, cut, opening, closing):
            balance = 0
            for i in range(start, len(text)):
                if text[i] == opening:
                    balance += 1
                elif text[i] == closing:
                    balance -= 1
                if balance >= 0:
                    continue
                for j in range(cut, i + 1):
                    if text[j] == closing and (j == cut or text[j - 1] != closing):
                        trim(text[:j] + text[j + 1 :], i, j, opening, closing)
                return
            if opening == "(":
                trim(text[::-1], 0, 0, ")", "(")
            else:
                out.append(text[::-1])

        trim(s, 0, 0, "(", ")")
        return out
```

时间为 最坏 O(n·2ᵖ)，p 为括号数量，辅助空间为 O(n²)，不含输出。

## 边界与验证

按删除位置递增搜索，相邻相同右括号只选第一个。翻转第二次才能恢复字母的原始次序。

本地通过 3 组公开输入和 203 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

广度优先搜索 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
