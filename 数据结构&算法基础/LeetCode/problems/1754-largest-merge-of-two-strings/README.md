# 1754. 构造字典序最大的合并字符串

[力扣中国站原题](https://leetcode.cn/problems/largest-merge-of-two-strings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

每次取两个串之一的首字符拼接，保持各自相对顺序，求字典序最大的合并串。

## 比较剩余后缀来决定相同首字符的来源

每次比较两个完整剩余串，取字典序较大者的首字符。若一侧耗尽，把另一侧整个接到末尾。

## 为什么成立

首字符不等时取较大者必优。首字符相同时，在公共前缀内可以互换两串的取用角色，直到两侧消耗相等或某侧先到差异处。前者结果不变，后者让较大后缀先到差异处不会更差。

## Python 3 实现

```python
class Solution:
    def largestMerge(self, word1, word2):
        ans = []
        while word1 and word2:
            if word1 < word2:
                word1, word2 = word2, word1
            ans.append(word1[0])
            word1 = word1[1:]
        return "".join(ans) + word1 + word2
```

时间为 O((m+n)²)，含字符串切片，辅助空间为 O(m+n)。

## 边界与验证

若一串为另一串的前缀，优先使用较长的串。题目长度上限为三千，切片开销已计入复杂度。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
