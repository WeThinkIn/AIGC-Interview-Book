# 1781. 所有子字符串美丽值之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-beauty-of-all-substrings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

每个子串的美丽值为最高频次与最低正频次之差，求所有子串的美丽值之和。

## 维护字符频率与频率对应的字符种数

固定起点并扩展右端，同时记录每个字符的出现次数和每种正频次下有多少字符。新字符使最小频次变为一，原最低频次清空时最小值加一。

## 为什么成立

一次扩展只让一个字符从 f 移到 f+1。若最小桶被移空，新桶中至少有该字符，所以最小值只能增加一。最大值也只会在原最高频字符增加时上升。

## Python 3 实现

```python
class Solution:
    def beautySum(self, s):
        ans = 0
        for i in range(len(s)):
            freq = {}
            counts = [0] * (len(s) + 1)
            high = low = 0
            for j in range(i, len(s)):
                c = s[j]
                old = freq.get(c, 0)
                freq[c] = old + 1
                counts[old + 1] += 1
                if old == 0:
                    low = 1
                else:
                    counts[old] -= 1
                    if old == low and not counts[old]:
                        low += 1
                if old == high:
                    high += 1
                ans += high - low
        return ans
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

没有出现的字符不参与最小值比较。仅有一种字符的子串贡献为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
