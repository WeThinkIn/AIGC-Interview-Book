# 1048. 最长字符串链

[力扣中国站原题](https://leetcode.cn/problems/longest-string-chain/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

从词表中找出最长的单词链，每一步只能插入一个字符，原有字符顺序保持不变。

## 从长词删去一位查找已完成的前驱

按长度升序处理词表，删去当前单词的任意一位，用所得短词查询历史最长链，再加上当前单词。

## 为什么成立

合法前驱一定能通过删除新增字符得到，且它比当前词短一位，因而在扫描时已处理完毕。所有可能前驱中最长的链接上当前词就是最优值。

## Python 3 实现

```python
class Solution:
    def longestStrChain(self, words):
        dp = {}
        for w in sorted(words, key=len):
            dp[w] = 1 + max(dp.get(w[:i] + w[i + 1 :], 0) for i in range(len(w)))
        return max(dp.values())
```

时间为 期望 O(n log n+nL²)，辅助空间为 O(n+L)，不计已有词串。

## 边界与验证

L 为最大词长。相同前驱由多个位置删除得到也只需取最大值，重复单词不会增加链长。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
