# 1930. 长度为 3 的不同回文子序列

[力扣中国站原题](https://leetcode.cn/problems/unique-length-3-palindromic-subsequences/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

求字符串中长度恰为三的不同回文子序列数。

## 固定两端字母并统计最外出现之间的不同字符

逐个选择出现过的字符作为回文两端，定位第一次和最后一次出现，在两者之间统计不同的中间字符数量。

## 为什么成立

能作为中间字符的所有位置都在最外侧这两个端点之间。反过来，中间任一字符都可与这两个端点组成回文。固定两端后只按中间字符去重即可。

## Python 3 实现

```python
class Solution:
    def countPalindromicSubsequence(self, s):
        ans = 0
        for c in set(s):
            i, j = s.find(c), s.rfind(c)
            if j > i + 1:
                ans += len(set(s[i + 1 : j]))
        return ans
```

时间为 O(Σn)，Σ 为字母种类数，辅助空间为 O(n)，含切片。

## 边界与验证

中间字符允许和外侧相同。两端之间没有位置时没有贡献。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
