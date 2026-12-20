# 2024. 考试的最大困扰度

[力扣中国站原题](https://leetcode.cn/problems/maximize-the-confusion-of-an-exam/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

最多翻转 k 个判断题答案，使相邻相同答案连续段尽可能长。

## 滑动窗口只维护可实现的最大长度

记录窗口中 T 的数量，另一种字符数由窗口长度相减得到。若较少的一种超过 k，就右移左端一次保留旧的最大长度。

## 为什么成立

窗口全部变为同一字符的最少修改量是较少字符的数量。每加入一个新字符，最大合法长度最多增加一，只有当前增长后的窗口可带来新纪录，失败时维持原长度即可。

## Python 3 实现

```python
class Solution:
    def maxConsecutiveAnswers(self, answerKey, k):
        left = count = 0
        for right, x in enumerate(answerKey):
            count += x == "T"
            if min(count, right - left + 1 - count) > k:
                count -= answerKey[left] == "T"
                left += 1
        return len(answerKey) - left
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

可以把答案统一成任一字符。最后窗口未必合法，但长度保存的是已获得的最好纪录。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 二分查找 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
