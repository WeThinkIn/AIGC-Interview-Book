# 72. 编辑距离

[中国站原题](https://leetcode.cn/problems/edit-distance/) · 多维动态规划 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/edit-distance/submissions/764031066/)已核对 1149/1149 个用例。运行时间 28 ms，击败 **96.47%**，内存 19 MB，击败 98.61%。 [查看同语言对比](../../官方判题.md)

插入、删除或替换一个字符均花费一步，求把一个单词改成另一个单词的最少步数。

## 一行数组保留编辑距离的三种前驱

让较短字符串作为列。更新当前格前把原 dp[j] 存为上方旧值，diag 保存上一轮左上角。字符相同时沿用左上角，否则取上方、左方、左上方的最小代价加一。

## 为什么成立

最后一步只能是删除原字符、补入目标字符或替换末字符，分别对应三种更短的前缀。末字符相同时存在无需改动它的最优方案。原行左上值在覆盖前单独保存即可压缩空间。

## Python 3

```python
class Solution:
    def minDistance(self, word1, word2):
        if len(word1) < len(word2):
            word1, word2 = word2, word1
        dp = list(range(len(word2) + 1))
        for i, a in enumerate(word1, 1):
            diag, dp[0] = dp[0], i
            for j, b in enumerate(word2, 1):
                up = dp[j]
                dp[j] = diag if a == b else min(diag, up, dp[j - 1]) + 1
                diag = up
        return dp[-1]
```

时间为 O(mn)，辅助空间为 O(min(m,n))。

## 边界与验证

初始化第 0 行和第 0 列为前缀长度。空串到非空串的距离等于后者长度。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 最长公共子序列](../1143-longest-common-subsequence/README.md) · [下一题 · 只出现一次的数字](../0136-single-number/README.md)
