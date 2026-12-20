# 4142. 最小平衡分割点

[力扣中国站原题](https://leetcode.cn/problems/smallest-balanced-split-queries/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4101-4200.md)

对每次字母区间查询，找最早的切分下标，使左右两侧落在区间内的不同字母数相等。

## 按首次与末次出现位置找平衡点

预处理每个字母的首次和末次出现位置。一次查询命中 m 种字母，就得到 2m 个事件。设左侧种类数减右侧种类数为差值，切分点从字符串前移向末尾时，每跨过一个事件，差值就增加 1。

## 为什么成立

差值初始为 −m，刚好经历 m 个事件时变成零。排序后第 m 个位置严格小于第 m+1 个位置时，前者就是最早候选。没有命中字母时返回 0。q 为查询次数，u 为不同查询数，可缓存重复查询。

## Python 3 实现

```python
class Solution:
    def balancedSplits(self, s: str, queries: list[str]) -> list[int]:
        first, last = {}, {}
        for i, ch in enumerate(s):
            first.setdefault(ch, i)
            last[ch] = i
        cache = {}
        for query in set(queries):
            low, high = query
            points = []
            for ch, pos in first.items():
                if low <= ch <= high:
                    points.extend((pos, last[ch]))
            count = len(points) // 2
            if count == 0:
                cache[query] = 0
                continue
            points.sort()
            # 每个字母首次进入左边、最后离开右边时，各贡献一个事件。
            candidate = points[count - 1]
            cache[query] = candidate if candidate < points[count] and candidate < len(s) - 1 else -1
        return [cache[q] for q in queries]
```

时间为 O(n + q + uσ log σ)，σ = 26，辅助空间为 O(u + σ)，不含返回数组。

## 边界与验证

只出现一次的字母会在同一位置贡献两个事件。若两个中间事件重合，差值会直接从负数跳到正数，不能返回该位置。

本地通过 3 组公开输入和 320 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
