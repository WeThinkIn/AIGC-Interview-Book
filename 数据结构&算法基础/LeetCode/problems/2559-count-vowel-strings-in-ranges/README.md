# 2559. 统计范围内的元音字符串数

[力扣中国站原题](https://leetcode.cn/problems/count-vowel-strings-in-ranges/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

多次统计一个闭区间中首尾字母都是元音的单词数。

## 预存首尾都是元音的累计数量

每个单词只检查首尾两个字母，将是否符合条件累加到前缀数组。

## 为什么成立

右端之后的累计值减去左端之前的累计值，恰好留下查询区间里的有效单词。

## Python 3 实现

```python
class Solution:
    def vowelStrings(self, words, queries):
        prefix = [0]
        for w in words:
            prefix.append(prefix[-1] + (w[0] in "aeiou" and w[-1] in "aeiou"))
        return [prefix[r + 1] - prefix[l] for l, r in queries]
```

时间为 O(n+q)，辅助空间为 O(n)，不计返回值。

## 边界与验证

单字母单词只要该字母是元音就计一次。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
