# 1170. 比较字符串最小字母出现频次

[力扣中国站原题](https://leetcode.cn/problems/compare-strings-by-frequency-of-the-smallest-character/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

对每个查询词，统计词表中最小字母出现次数严格大于查询词对应次数的单词数。

## 排序最小字母频次并二分查右边界

预处理词表中每个词的最小字母频次并按数值排序。查询时用右二分确定末个不大于查询值的位置之后还剩多少个词。

## 为什么成立

有序数组的右边界把所有小于等于查询频次的值放在左边，右侧全部严格更大，所以右侧长度就是答案。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def numSmallerByFrequency(self, queries, words):
        def freq(w):
            return w.count(min(w))

        values = sorted(map(freq, words))
        return [len(values) - bisect_right(values, freq(q)) for q in queries]
```

时间为 O(S+(n+q) log(n+1))，辅助空间为 O(n)，不含输出。

## 边界与验证

S 是总字符数。相同频次不计入，词表中重复的单词按出现次数分别统计。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
