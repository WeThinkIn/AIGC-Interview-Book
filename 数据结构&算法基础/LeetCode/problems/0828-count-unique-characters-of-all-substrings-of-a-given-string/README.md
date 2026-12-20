# 828. 统计子串中的唯一字符

[力扣中国站原题](https://leetcode.cn/problems/count-unique-characters-of-all-substrings-of-a-given-string/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

对每个子串计算只出现一次的字符个数，求所有子串的总和。

## 按每个字符的单次出现贡献计数

对每种字符记最近两次出现位置。读到下一次时，结算中间那次出现可以单独被多少个子串包含。最后用字符串末端作为右边界补计。

## 为什么成立

连续三次出现位置为 a、b、i 时，只含中间这次的子串有 b−a 种左端点和 i−b 种右端点。每个唯一字符贡献都对应一个明确的位置，所以可以相加。

## Python 3 实现

```python
class Solution:
    def uniqueLetterString(self, s):
        recent = {}
        answer = 0
        for i, c in enumerate(s):
            a, b = recent.get(c, (-1, -1))
            answer += (b - a) * (i - b)
            recent[c] = (b, i)
        for a, b in recent.values():
            answer += (b - a) * (len(s) - b)
        return answer
```

时间为 O(n)，辅助空间为 O(σ)，σ 为字符种数。

## 边界与验证

首次出现前用负一作左边界，最后一次出现后用串长作右边界。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
