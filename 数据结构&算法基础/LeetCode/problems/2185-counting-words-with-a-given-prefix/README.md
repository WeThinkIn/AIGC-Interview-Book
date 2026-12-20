# 2185. 统计包含给定前缀的字符串

[力扣中国站原题](https://leetcode.cn/problems/counting-words-with-a-given-prefix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

统计给定单词数组中以指定字符串开头的单词数量。

## 只比较前缀覆盖的字符

逐个调用字符串的 startswith 判断，直接对布尔结果求和。

## 为什么成立

前缀判定只依赖字符串起始的若干个字符。每个满足条件的位置都贡献一次，恰好等于题目要求的数量。wᵢ 为词长，p 为前缀长度。

## Python 3 实现

```python
class Solution:
    def prefixCount(self, words, pref):
        return sum(word.startswith(pref) for word in words)
```

时间为 O(∑ min(wᵢ,p)+n)，辅助空间为 O(1)。

## 边界与验证

同一个单词出现多次也要分别计入。比前缀短的单词会直接判定为不符合。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 字符串匹配

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
