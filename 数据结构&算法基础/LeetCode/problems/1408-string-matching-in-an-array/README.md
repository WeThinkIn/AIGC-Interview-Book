# 1408. 数组中的字符串匹配

[力扣中国站原题](https://leetcode.cn/problems/string-matching-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

找出数组中作为另一个单词连续子串出现的所有单词。

## 按长度筛除不可能的包含关系

先按长度排序，只检查每个单词是否出现在后面的某个词中，找到一次就停止。

## 为什么成立

题目保证单词互异，能完整包含当前单词的另一个词必然更长。因此所有可行目标都位于排序后方。

## Python 3 实现

```python
class Solution:
    def stringMatching(self, words):
        ordered = sorted(words, key=len)
        return [
            w
            for i, w in enumerate(ordered)
            if any(w in ordered[j] for j in range(i + 1, len(ordered)))
        ]
```

时间为 O(n²L²) 保守上界，L 为最长单词长度，辅助空间为 O(n)。

## 边界与验证

同一单词即使出现在多处也只输出一次。单词必须连续出现。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 字符串匹配

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
