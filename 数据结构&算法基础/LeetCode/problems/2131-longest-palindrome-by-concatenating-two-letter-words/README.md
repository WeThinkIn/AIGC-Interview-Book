# 2131. 连接两字母单词得到的最长回文串

[力扣中国站原题](https://leetcode.cn/problems/longest-palindrome-by-concatenating-two-letter-words/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

用若干两字母单词拼接回文串，每个单词最多使用一次，求最长长度。

## 把镜像单词配对并预留一个中心

统计各单词数量。不同字符组成的词与倒序词按较小数量配对，相同字符组成的词两两配对，剩下的单词可提供一个中心。

## 为什么成立

沿回文中心镜像时，左右长度为二的块必须互为逆序，因而各类配对的上界可以分别达到。剩余位置至多容纳一个自回文块。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def longestPalindrome(self, words):
        freq = Counter(words)
        length = center = 0
        for w, count in freq.items():
            a, b = w
            if a == b:
                length += count // 2 * 4
                if count % 2:
                    center = 2
            elif a < b:
                length += min(count, freq[b + a]) * 4
        return length + center
```

时间为 O(n)，辅助空间为 O(Σ²)，Σ 为字母表大小。

## 边界与验证

不同字符的两种方向只处理一种，多个可当中心的词也只加两位。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
