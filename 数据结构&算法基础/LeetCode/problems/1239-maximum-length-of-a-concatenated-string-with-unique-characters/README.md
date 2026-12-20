# 1239. 串联字符串的最大长度

[力扣中国站原题](https://leetcode.cn/problems/maximum-length-of-a-concatenated-string-with-unique-characters/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

从若干单词中按原序选择一部分拼接，求不含重复字符的最长结果。

## 用位掩码扩展所有可行字符集合

先排除自身已经有重复字母的单词。把每个词表示成字符位集合，从空集合开始，当前词与已有集合互不相交时才产生新的合并状态。

## 为什么成立

每个合法子序列对当前词只有选和不选两种决定。位与为零恰好说明加入该词不会引入重复字母，合并后的置位数就是长度。

## Python 3 实现

```python
class Solution:
    def maxLength(self, arr):
        masks = [0]
        for w in arr:
            if len(set(w)) != len(w):
                continue
            v = sum(1 << (ord(c) - 97) for c in w)
            masks.extend([m | v for m in masks if not m & v])
        return max(m.bit_count() for m in masks)
```

时间为 O(S+2ⁿ)，辅助空间为 O(2ⁿ)。

## 边界与验证

S 是所有词的总长度。必须从旧状态批量扩展，不能在本轮继续选同一个单词。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
