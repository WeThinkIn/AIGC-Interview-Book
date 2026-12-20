# 2586. 统计范围内的元音字符串数

[力扣中国站原题](https://leetcode.cn/problems/count-the-number-of-vowel-strings-in-range/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

统计给定闭区间内首尾字母都为元音的单词个数。

## 直接检查闭区间中每个单词的首尾

只遍历左右端点之间的下标，分别判断第一个和最后一个字母是否为元音。

## 为什么成立

条件只依赖两个端点，其他字符不会影响计数。把同时通过两个条件的单词逐个相加即可。

## Python 3 实现

```python
class Solution:
    def vowelStrings(self, words, left, right):
        return sum(
            words[i][0] in "aeiou" and words[i][-1] in "aeiou"
            for i in range(left, right + 1)
        )
```

时间为 O(r−l+1)，辅助空间为 O(1)。

## 边界与验证

右端点也要检查。使用下标遍历可以避免复制切片。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
