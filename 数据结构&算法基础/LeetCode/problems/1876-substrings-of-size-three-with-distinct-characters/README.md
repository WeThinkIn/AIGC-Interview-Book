# 1876. 长度为三且各字符不同的子字符串

[力扣中国站原题](https://leetcode.cn/problems/substrings-of-size-three-with-distinct-characters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

求长度恰为三且三个字符各不相同的子串个数。

## 逐个检查相邻三个字符

从第三个字符开始，把每个位置作为右端点，检查它和前两位之间的三对字符是否都不相等。

## 为什么成立

每个长度为三的子串都有唯一的右端点。三对字符两两不等是三者互异的充要条件，因此逐个累计即可。

## Python 3 实现

```python
class Solution:
    def countGoodSubstrings(self, s):
        return sum(
            s[i - 2] != s[i - 1] and s[i - 2] != s[i] and s[i - 1] != s[i]
            for i in range(2, len(s))
        )
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

重叠子串分别计数。长度不足三时没有合法右端点。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
