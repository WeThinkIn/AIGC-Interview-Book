# 1422. 分割字符串的最大得分

[力扣中国站原题](https://leetcode.cn/problems/maximum-score-after-splitting-a-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

把二进制字符串分成两个非空子串，最大化左侧零的个数加右侧一的个数。

## 移动分隔线并更新左右贡献

假定所有字符都在右侧，初始分数为一的总数。把字符依次移到左侧，零使分数加一，一使分数减一。

## 为什么成立

每次仅有越过分隔线的一个字符改变贡献。每个合法切分都会恰好出现一次。

## Python 3 实现

```python
class Solution:
    def maxScore(self, s):
        score = s.count("1")
        best = 0
        for i in range(len(s) - 1):
            score += 1 if s[i] == "0" else -1
            best = max(best, score)
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

第一次移动后再更新答案，最后一个字符必须留在右侧。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
