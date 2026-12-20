# 1967. 作为子字符串出现在单词中的字符串数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-strings-that-appear-as-substrings-in-word/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

求给定模式列表中有多少个元素作为连续子串出现在目标单词里。

## 逐项检查连续子串出现性

对每个模式使用字符串包含判断，累计出现过的模式数。

## 为什么成立

每个列表位置独立贡献零或一，是否出现仅取决于有没有一个连续片段与该模式一致。按项累计正好符合定义。

## Python 3 实现

```python
class Solution:
    def numOfStrings(self, patterns, word):
        return sum(p in word for p in patterns)
```

时间为 O(Σ(n·mᵢ)) 保守上界，n 为目标词长度，mᵢ 为各模式长度，辅助空间为 O(1)，不计字符串查找内部实现。

## 边界与验证

单个模式多次出现仍只贡献一次，列表中相同的模式则按不同位置计数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
