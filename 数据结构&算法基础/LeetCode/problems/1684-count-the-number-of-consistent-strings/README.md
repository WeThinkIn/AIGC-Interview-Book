# 1684. 统计一致字符串的数目

[力扣中国站原题](https://leetcode.cn/problems/count-the-number-of-consistent-strings/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

统计所有字符均属于允许集合的单词数量。

## 将允许字符建集合后逐词检查

把允许的字母放入集合，逐个单词检查其字符是否全部被包含。

## 为什么成立

集合包含检查对每个字符验证成员关系，只有全部通过的单词才贡献一次。单词内部重复字符不会改变判断。

## Python 3 实现

```python
class Solution:
    def countConsistentStrings(self, allowed, words):
        letters = set(allowed)
        return sum(letters.issuperset(w) for w in words)
```

时间为 O(A+L) 期望，A 为允许串长度，L 为总词长，辅助空间为 O(1)，字母表固定。

## 边界与验证

允许串中存在单词没有用到的字符是合法的。相同单词的多次出现分别计数。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
