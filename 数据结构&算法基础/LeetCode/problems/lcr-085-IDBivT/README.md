# LCR 085. 括号生成

[力扣中国站原题](https://leetcode.cn/problems/IDBivT/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

列出恰好使用 n 对圆括号的全部合法字符串。

## 只扩展右括号不超过左括号的前缀

记录已放置的左右括号数。左括号未达到 n 时允许继续放左括号。右括号数严格少于左括号数时才允许闭合一对。右括号达到 n 就可以输出。

## 为什么成立

合法串任一前缀的右括号数都不会更多，否则该前缀已无法修复。每个保留的前缀都能补成合法串，每个完整字符串在搜索树上有唯一的选择序列。Cₙ 是第 n 个卡特兰数。

## Python 3 实现

```python
class Solution:
    def generateParenthesis(self, n: int):
        path, result = [], []

        def visit(opens, closes):
            if closes == n:
                result.append("".join(path))
                return
            if opens < n:
                path.append("(")
                visit(opens + 1, closes)
                path.pop()
            if closes < opens:
                path.append(")")
                visit(opens, closes + 1)
                path.pop()

        visit(0, 0)
        return result
```

时间为 O(n·Cₙ)，辅助空间为 O(n) 不含输出。

## 边界与验证

n=3 应当得到 5 个不同结果。只检查最终左右数量相等会接受一开始就闭合的非法字符串。

本地通过 2 组公开输入和 8 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
