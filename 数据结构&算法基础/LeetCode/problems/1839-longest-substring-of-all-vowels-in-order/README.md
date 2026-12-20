# 1839. 所有元音按顺序排布的最长子字符串

[力扣中国站原题](https://leetcode.cn/problems/longest-substring-of-all-vowels-in-order/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

找出只由五个元音构成、每种元音至少一次且顺序为 a、e、i、o、u 的最长连续子串。

## 在非递减元音段内统计不同字母数

当前字母比前一个小时重新开段，相等则延续，更大则增加当前段的不同字母数。集齐五种时更新最大长度。

## 为什么成立

输入字母表恰好是这五种元音。非递减段中每种字母只能形成一块，发生四次严格上升就意味着所有五个元音都出现了。

## Python 3 实现

```python
class Solution:
    def longestBeautifulSubstring(self, word):
        best = groups = 0
        start = 0
        for i, ch in enumerate(word):
            if i == 0 or ch < word[i - 1]:
                start = i
                groups = 1
            elif ch > word[i - 1]:
                groups += 1
            if groups == 5:
                best = max(best, i - start + 1)
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

跳过中间某种元音的序列无法累计到五种。最后一段可能直达字符串末尾，更新答案不能只放在重开段时。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
