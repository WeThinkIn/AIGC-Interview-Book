# 1456. 定长子串中元音的最大数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-vowels-in-a-substring-of-given-length/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

求任一长度为 k 的子串中最多包含多少个元音。

## 移动固定长度窗口并更新元音计数

先统计前 k 个字符中的元音数量。每次右移只更新新进入和刚离开的两个字符的贡献。

## 为什么成立

相邻窗口的交集完全相同，扣去旧左端并加入新右端就得到准确的新计数。遍历覆盖全部起点。

## Python 3 实现

```python
class Solution:
    def maxVowels(self, s, k):
        vowels = set("aeiou")
        curr = sum(s[i] in vowels for i in range(k))
        best = curr
        for i in range(k, len(s)):
            curr += (s[i] in vowels) - (s[i - k] in vowels)
            if curr > best:
                best = curr
                if best == k:
                    return best
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

k 等于字符串长度时只有首个窗口。达到 k 个元音即已达到上界。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
