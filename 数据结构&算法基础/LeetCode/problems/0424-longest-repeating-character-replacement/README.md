# 424. 替换后的最长重复字符

[力扣中国站原题](https://leetcode.cn/problems/longest-repeating-character-replacement/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/longest-repeating-character-replacement/submissions/764048958/)已核对 54/54 个用例。运行时间 64 ms，击败 **97.26%**，内存 19.2 MB，击败 98.63%。 [查看同语言对比](../../官方判题.md)

最多替换 k 个字符，求能变成同一种字母的最长连续子串长度。

## 用历史最高频数控制窗口长度

右端逐个读入字符，保存窗口里曾出现的最高同字符数量。当新长度超过该数量加 k 时，左端也前进一步，让窗口长度保持不变。

## 为什么成立

窗口每轮只可能增长或维持。最高频数刚增大时有真实窗口达到该频数，之后可以把这段扩展至最高频数加 k 而仍能完成替换。过期的高频记录只会保留已有长度，不会凭空创造更长的可行值。

## Python 3 实现

```python
class Solution:
    def characterReplacement(self, s, k):
        count = {}
        left = largest = 0
        for right, c in enumerate(s):
            count[c] = count.get(c, 0) + 1
            largest = max(largest, count[c])
            if right - left + 1 > largest + k:
                count[s[left]] -= 1
                left += 1
        return len(s) - left
```

时间为 O(n)，辅助空间为 O(Σ)，题设仅含大写字母。

## 边界与验证

这里求的是最大长度，扫描结束时保留下来的窗口本身未必是一个最优方案。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
