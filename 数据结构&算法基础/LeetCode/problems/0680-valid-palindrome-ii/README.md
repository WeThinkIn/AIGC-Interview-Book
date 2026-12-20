# 680. 验证回文串 II

[力扣中国站原题](https://leetcode.cn/problems/valid-palindrome-ii/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/valid-palindrome-ii/submissions/764152890/)已核对 477/477 个用例。运行时间 62 ms，击败 **44.34%**，内存 19.1 MB，击败 99.61%。 [查看同语言对比](../../官方判题.md)

判断一段字符串能否通过至多一次删除变成回文。

## 首次失配时分别跳过一个端点

左右字符相同时继续向内。首次遇到不同字符时，分别检查删掉左边或右边之后的中间部分。

## 为什么成立

已经相等的两端可以配成一对。失配时若删除内部的字符，两端仍然不同，故只需检查两种端点删除。

## Python 3 实现

```python
class Solution:
    def validPalindrome(self, s):
        i, j = 0, len(s) - 1
        while i < j and s[i] == s[j]:
            i += 1
            j -= 1
        if i >= j:
            return True

        def same(lo, hi):
            while lo < hi:
                if s[lo] != s[hi]:
                    return False
                lo += 1
                hi -= 1
            return True

        return same(i + 1, j) or same(i, j - 1)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

删除后不再有第二次机会。剩余区间必须完整匹配，用下标传递边界可避免复制切片。

本地通过 3 组公开输入和 1022 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
