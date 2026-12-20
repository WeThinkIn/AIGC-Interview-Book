# 139. 单词拆分

[中国站原题](https://leetcode.cn/problems/word-break/) · 动态规划 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/word-break/submissions/764030617/)已核对 50/50 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 82.25%。 [查看同语言对比](../../官方判题.md)

判断字符串能否按字典中的词连续切分，允许一个词反复使用。

## 只从可切分前缀尝试可能的词长

把单词放入集合，并将不同词长排序。位置 end 可达，当且仅当存在某个词长 size，使 end−size 可达，且两位置之间的字符串在字典中。

## 为什么成立

每个完整切分都有唯一的最后一个单词。枚举它的长度并检查前缀，恰好覆盖所有最后一步。B 是字典总字符数，m 是词数，d 是不同长度数，L 是最长词长。Python 切片和初次哈希需要读取字符。

## Python 3

```python
class Solution:
    def wordBreak(self, s, wordDict):
        words = set(wordDict)
        lengths = sorted({len(w) for w in words})
        reachable = bytearray(len(s) + 1)
        reachable[0] = 1
        for end in range(1, len(s) + 1):
            for size in lengths:
                start = end - size
                if start < 0:
                    break
                if reachable[start] and s[start:end] in words:
                    reachable[end] = 1
                    break
        return bool(reachable[-1])
```

时间为 期望 O(B + d log d + ndL)，辅助空间为 O(n + m + L)。

## 边界与验证

空前缀应当可达。只贪心选最长单词可能把后续切分堵死，例如 cars 配合 car、ca、rs。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 零钱兑换](../0322-coin-change/README.md) · [下一题 · 最长递增子序列](../0300-longest-increasing-subsequence/README.md)
