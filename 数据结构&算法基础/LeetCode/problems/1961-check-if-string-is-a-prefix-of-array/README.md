# 1961. 检查字符串是否为数组前缀

[力扣中国站原题](https://leetcode.cn/problems/check-if-string-is-a-prefix-of-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

判断目标字符串是否等于单词数组从开头起若干个完整单词的拼接。

## 从当前位置逐个匹配完整单词

用指针记录目标中已经匹配的长度，检查下一个单词能否从该处完整匹配。每个单词结束时检查是否刚好耗尽目标。

## 为什么成立

只能按顺序使用开头的单词，不能跳过任何字符，所以一旦某个单词不匹配，任何更长前缀都不能成功。正好在单词边界用完目标时可构成所需前缀。

## Python 3 实现

```python
class Solution:
    def isPrefixString(self, s, words):
        i = 0
        for w in words:
            if not s.startswith(w, i):
                return False
            i += len(w)
            if i == len(s):
                return True
        return False
```

时间为 O(n+L)，n 为串长，L 为读取的词总长，辅助空间为 O(1)。

## 边界与验证

目标只覆盖某个单词的一部分时不算匹配。全部单词用完后目标还未结束也应返回假。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
