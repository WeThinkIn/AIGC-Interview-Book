# 3389. 使字符频率相等的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-make-character-frequencies-equal/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3301-3400.md)

允许插入、删除或把字母改成下一字母，求让所有出现字母的频率相等所需的最少操作。

## 固定目标频率后比较单个字母和相邻两字母的调整代价

枚举共同频率。单个字母可以全部删除，也能增减到目标频率。若前一个字母有余量、当前字母缺少，就把多余的前字母直接改到当前字母，用一次替代一次删除加一次插入。

## 为什么成立

跨两级以上的转换不优于删除再插入，连续传递也能用这两步代替。故存在最优方案只使用互不重叠的相邻转移。相邻一对的代价是前者多余量与后者缺口的较大值，用前两个前缀最优值即可转移。f 为最大原频率。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def makeStringGood(self, s):
        freq = Counter(s)
        values = [freq[chr(97 + i)] for i in range(26)]
        best = len(s)
        for goal in range(1, max(values) + 1):
            prev = 0
            a = b = 0
            for x in values:
                cur = b + min(x, abs(x - goal))
                if x < goal and prev:
                    extra = prev - goal if prev >= goal else prev
                    cur = min(cur, a + max(extra, goal - x))
                a, b = b, cur
                prev = x
            best = min(best, b)
        return best
```

时间为 O(n+26f)，辅助空间为 O(26)。

## 边界与验证

目标大于原最大频率只会引入更多补充操作。字母 z 不允许绕回 a，扫描只沿字母表正序进行。

本地通过 3 组公开输入和 180 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 动态规划 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
