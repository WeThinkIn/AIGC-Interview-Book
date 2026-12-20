# 2062. 统计字符串中的元音子字符串

[力扣中国站原题](https://leetcode.cn/problems/count-vowel-substrings-of-a-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

求只含元音且五种元音都至少出现一次的连续子串数量。

## 按右端点统计包含五个元音的起点范围

扫描到辅音就清空记录，从下一个位置重新开始。遇元音时更新其最后位置，五种齐全时取这五个位置中的最小值作为最晚可选起点。

## 为什么成立

在当前纯元音段中，起点不晚于五个最后位置的最小值才能包含全部元音，而且每个这样的起点都可行。按右端点累加互不重复。

## Python 3 实现

```python
class Solution:
    def countVowelSubstrings(self, word):
        last = {}
        start = ans = 0
        for i, c in enumerate(word):
            if c not in "aeiou":
                last.clear()
                start = i + 1
            else:
                last[c] = i
                if len(last) == 5:
                    ans += min(last.values()) - start + 1
        return ans
```

时间为 O(n)，元音只有五种，辅助空间为 O(1)。

## 边界与验证

连续辅音会不断更新段起点。元音可以重复出现。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
