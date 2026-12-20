# 1328. 破坏回文串

[力扣中国站原题](https://leetcode.cn/problems/break-a-palindrome/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

恰好替换回文串的一个字母，使结果不再回文且字典序最小。

## 优先降低左半段的首个非 a 字符

先在左半段寻找能变小的位置并改成 a。若找不到就把最后一个 a 提升为 b。

## 为什么成立

能降低字典序时，最早的可改位置和最小的字母构成最优选择。左半段全为 a 时右半段也全为 a，只能尽量靠后地增加一个字母。

## Python 3 实现

```python
class Solution:
    def breakPalindrome(self, palindrome):
        n = len(palindrome)
        if n < 2:
            return ""
        for i in range(n // 2):
            if palindrome[i] != "a":
                return palindrome[:i] + "a" + palindrome[i + 1 :]
        return palindrome[:-1] + "b"
```

时间为 O(n)，辅助空间为 O(n)，含字符串切片。

## 边界与验证

只改中心字符无法破坏回文。长度为一时无解。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
