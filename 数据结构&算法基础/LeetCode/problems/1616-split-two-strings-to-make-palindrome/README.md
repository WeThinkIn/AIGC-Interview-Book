# 1616. 分割两个字符串得到回文串

[力扣中国站原题](https://leetcode.cn/problems/split-two-strings-to-make-palindrome/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

在两个等长串同一位置切开，取一串的前缀和另一串的后缀，判断能否拼成回文。

## 从两端交叉匹配后核对剩余中段

分别尝试两种前后缀方向，从外向内匹配不同来源的字符。第一次失配后，检查任一原串的剩余中段能否独立构成回文。

## 为什么成立

若切点仍在失配两端之间，这两个字符会来自不同串而不能匹配。因此切点必须在中段之外，中段只能完整来自其中一串。若其中一段为回文，恰在边界切分即可构造答案。

## Python 3 实现

```python
class Solution:
    def checkPalindromeFormation(self, a, b):
        def ok(x, y):
            l, r = 0, len(x) - 1
            while l < r and x[l] == y[r]:
                l += 1
                r -= 1
            if l >= r:
                return True
            p = x[l : r + 1]
            if p == p[::-1]:
                return True
            p = y[l : r + 1]
            return p == p[::-1]

        return ok(a, b) or ok(b, a)
```

时间为 O(n)，辅助空间为 O(n)，含切片。

## 边界与验证

前缀或后缀允许为空。若两端一直匹配到相遇，中心字符来自任意一侧都成立。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
