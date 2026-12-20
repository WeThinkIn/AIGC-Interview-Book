# 17. 电话号码的字母组合

[中国站原题](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/) · 回溯 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764029264/)已核对 24/24 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 20.76%。 [查看同语言对比](../../官方判题.md)

给定一串 2 到 9 的电话号码按键，列出每位各取一个字母的所有字符串。

## 逐位做字母集合的笛卡尔积

使用按数字下标索引的映射。起始有一个空前缀，每处理一位，就把每个已有前缀分别接上当前按键的每个字母。

## 为什么成立

处理完前 i 位，列表恰好包含所有长度为 i 的合法组合。下一位的每个字母都能独立选择，扩展后既不会遗漏也不会重复。P 表示各按键字母数的乘积。

## Python 3

```python
class Solution:
    def letterCombinations(self, digits: str):
        if not digits:
            return []
        groups = ("", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz")
        result = [""]
        for digit in digits:
            letters = groups[int(digit)]
            result = [prefix + ch for prefix in result for ch in letters]
        return result
```

时间为 O(nP)，辅助空间为 O(nP) 含中间结果。

## 边界与验证

7 和 9 对应四个字母。若兼容空输入，应返回空列表，不能把用于初始化的空前缀当成答案。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 子集](../0078-subsets/README.md) · [下一题 · 组合总和](../0039-combination-sum/README.md)
