# 859. 亲密字符串

[力扣中国站原题](https://leetcode.cn/problems/buddy-strings/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

判断能否恰好交换第一个字符串中的两个不同位置，使其等于第二串。

## 只保留两个不匹配位置

相同字符串只检查是否有重复字母。否则收集两串对应位置的不同字符对，最多允许出现两对，且必须互为颠倒。

## 为什么成立

一次交换只改变两个位置，若字符不同，这两个位置原本的值必须恰好互换。若交换后字符串完全不变，被交换的两个字符只能相同。

## Python 3 实现

```python
class Solution:
    def buddyStrings(self, s, goal):
        if len(s) != len(goal):
            return False
        if s == goal:
            return len(set(s)) < len(s)
        diff = []
        for a, b in zip(s, goal):
            if a != b:
                diff.append((a, b))
                if len(diff) > 2:
                    return False
        return len(diff) == 2 and diff[0] == diff[1][::-1]
```

时间为 O(n)，辅助空间为 O(1)，字母表固定。

## 边界与验证

题目要求必须交换一次，因此完全相同且没有重复字符也要返回假。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
