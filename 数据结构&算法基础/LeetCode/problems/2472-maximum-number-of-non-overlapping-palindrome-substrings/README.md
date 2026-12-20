# 2472. 不重叠回文子字符串的最大数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-non-overlapping-palindrome-substrings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

选出尽量多段互不重叠且长度至少为 k 的回文子串。

## 用 Manacher 算法判定最早结束的可选回文

把字符之间的空隙也作为中心，使用镜像半径和最右边界线性计算回文半径。按右端点递增检查长度为 k 和 k+1 的两个窗口，发现与已选部分不重叠的回文就立刻选取。

## 为什么成立

长回文不断去掉首尾两个字符，必能缩成长度 k 或 k+1 的回文，且不会增加冲突。按最早结束时间选中一段，可以替换任何最优方案的第一段而不影响后续，故重复贪心最优。

## Python 3 实现

```python
class Solution:
    def maxPalindromes(self, s, k):
        n = len(s)
        radius = [0] * (2 * n + 1)
        center = right = 0
        for i in range(2 * n + 1):
            length = min(radius[2 * center - i], right - i) if i < right else 0
            while i - length > 0 and i + length < 2 * n:
                lo = i - length - 1
                hi = i + length + 1
                if lo % 2 and s[lo // 2] != s[hi // 2]:
                    break
                length += 1
            radius[i] = length
            if i + length > right:
                center, right = i, i + length
        last = ans = 0
        for end in range(k, n + 1):
            if (
                end - last >= k
                and radius[2 * end - k] >= k
                or end - last > k
                and radius[2 * end - k - 1] > k
            ):
                ans += 1
                last = end
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

奇偶长度的回文分别以字符或间隙为中心。端点用右开区间表示，相接而不重叠的两段可以同时选。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 双指针 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
