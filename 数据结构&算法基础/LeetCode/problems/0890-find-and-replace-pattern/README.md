# 890. 查找和替换模式

[力扣中国站原题](https://leetcode.cn/problems/find-and-replace-pattern/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

找出能通过双射替换字符变为给定模式的所有单词。

## 比较两侧字符数与不同映射对数

把单词和模式按位置配对，计算不同字符对的数量，检查它是否同时等于两边各自不同字符的数量。

## 为什么成立

每个字符都至少参与一对；若配对数正好等于左侧字符数，每个左字符就恰有一个对应字符。右侧也满足同样条件，于是对应关系为双射。

## Python 3 实现

```python
class Solution:
    def findAndReplacePattern(self, words, pattern):
        def matches(w):
            return len(set(w)) == distinct == len(set(zip(w, pattern)))

        distinct = len(set(pattern))
        return [w for w in words if matches(w)]
```

时间为 O(L) 期望，L 为所有单词总长度，辅助空间为 O(σ²) 上界，σ 为字符种数。

## 边界与验证

题目保证所有单词和模式等长。只验证单向函数会错误接受多个字符映射到同一字母。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
