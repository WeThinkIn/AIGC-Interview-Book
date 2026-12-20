# 1520. 最多的不重叠子字符串

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-non-overlapping-substrings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

选出尽量多的不重叠子串，每个出现的字符必须在该子串内包含它的全部出现。数量相同时要求总长度最短。

## 扩展每种字符的最小闭合区间，重叠时保留内层

候选起点只能是某个字符的首次出现。向右扫描，遇到新字符就把右端扩展到它的最后一次出现。若有字符还出现在起点左侧，放弃该起点。

## 为什么成立

固定起点时，扩展得到的是所有可行答案都必须包含的最小区间。两个这样的区间若重叠，较晚开始的区间一定被前一个包含。换成内层不会减少数量，还能缩小长度。

## Python 3 实现

```python
class Solution:
    def maxNumOfSubstrings(self, s):
        first = {}
        last = {}
        for i, ch in enumerate(s):
            first.setdefault(ch, i)
            last[ch] = i
        intervals = []
        for ch, start in first.items():
            end = last[ch]
            i = start
            while i <= end:
                c = s[i]
                if first[c] < start:
                    break
                end = max(end, last[c])
                i += 1
            else:
                if intervals and start <= intervals[-1][1]:
                    intervals[-1] = (start, end)
                else:
                    intervals.append((start, end))
        return [s[a : b + 1] for a, b in intervals]
```

时间为 O(σn)，辅助空间为 O(σ) 不计输出。

## 边界与验证

要按起点升序处理。字典按首次插入的先后遍历，恰好满足这一顺序。σ 在题中至多为 26。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
