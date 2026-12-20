# 1624. 两个相同字符之间的最长子字符串

[力扣中国站原题](https://leetcode.cn/problems/largest-substring-between-two-equal-characters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

求两个相同字符之间最多能夹多少个字符，不含两端。

## 固定右端时取最早的相同字母

记录每种字母的首次位置，再次遇到相同字母时用当前位置减首次位置再减一。

## 为什么成立

对于固定右端，左端越早可容纳的字符越多。每一组最优端点都会在右端出现时得到考察。

## Python 3 实现

```python
class Solution:
    def maxLengthBetweenEqualCharacters(self, s):
        first = {}
        answer = -1
        for i, x in enumerate(s):
            answer = max(answer, i - first.setdefault(x, i) - 1)
        return answer
```

时间为 O(n) 期望，辅助空间为 O(1)，字母表固定。

## 边界与验证

从未重复时只有首次位置与自身比较，贡献负一。相同字符紧挨着时答案为零。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
