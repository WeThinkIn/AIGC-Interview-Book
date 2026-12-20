# 32. 最长有效括号

[中国站原题](https://leetcode.cn/problems/longest-valid-parentheses/) · 动态规划 · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764031563/)已核对 237/237 个用例。运行时间 10 ms，击败 **78.35%**，内存 20.1 MB，击败 63.16%。 [查看同语言对比](../../官方判题.md)

求只含圆括号的字符串中最长合法连续子串长度。

## 从两个方向消除不匹配括号

从左向右统计左右括号数，右括号超出时重置，相等时更新答案。再从右向左对称扫描，左括号超出时重置。

## 为什么成立

正向扫描遇到无法匹配的右括号时，跨过该位置的当前候选不可能有效。若一个合法片段被前面多余的左括号遮住，反向扫描会在这些左括号之前识别平衡段。两个方向合起来覆盖被多余括号分隔的最长有效区间。

## Python 3

```python
class Solution:
    def longestValidParentheses(self, s: str):
        best = left = right = 0
        for ch in s:
            if ch == "(":
                left += 1
            else:
                right += 1
            if left == right:
                best = max(best, left * 2)
            elif right > left:
                left = right = 0
        left = right = 0
        for ch in reversed(s):
            if ch == "(":
                left += 1
            else:
                right += 1
            if left == right:
                best = max(best, left * 2)
            elif left > right:
                left = right = 0
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 用未配对下标直接量出合法后缀

将最近一次无法匹配的右括号下标放在栈底，起初为负一。栈中其余位置存放待匹配的左括号。配对成功就弹出栈顶，用当前下标减去新的栈顶下标。

成功配对时，新栈顶之后到当前位置的括号都已成对。若向左多取一个字符就会包含尚未匹配的括号，因此测得的是以这里结尾的最长合法后缀。

时间为 O(n)，辅助空间为 O(n)。只需一趟扫描，遇到长串左括号时会使用线性空间。若更在意辅助空间，可选主实现的双向计数。

```python
class Solution:
    def longestValidParentheses(self, s):
        unmatched = [-1]
        best = 0
        for i, c in enumerate(s):
            if c == "(":
                unmatched.append(i)
            elif len(unmatched) == 1:
                unmatched[0] = i
            else:
                unmatched.pop()
                length = i - unmatched[-1]
                if length > best:
                    best = length
        return best
```

## 边界与验证

只正向扫描会漏掉 (() 后面的两个字符。遇到计数相等时不要清零，紧邻的合法段还能合并。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 分割等和子集](../0416-partition-equal-subset-sum/README.md) · [下一题 · 不同路径](../0062-unique-paths/README.md)
