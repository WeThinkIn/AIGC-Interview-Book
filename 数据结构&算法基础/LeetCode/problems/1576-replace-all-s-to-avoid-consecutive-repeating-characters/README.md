# 1576. 替换所有的问号

[力扣中国站原题](https://leetcode.cn/problems/replace-all-s-to-avoid-consecutive-repeating-characters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

把所有问号替换为小写字母，使相邻字符都不同，其他字符保持不变。

## 从三个候选字母中避开左右邻居

从左到右处理问号，选一个与已经确定的左邻和当前右邻不同的字母。只需尝试三种字母。

## 为什么成立

左右至多排除两种字母，因此总能选择一个候选。尚未处理的右侧问号在轮到它时也会避开当前字符。

## Python 3 实现

```python
class Solution:
    def modifyString(self, s):
        row = list(s)
        for i, x in enumerate(row):
            if x == "?":
                a = row[i - 1] if i else ""
                b = row[i + 1] if i + 1 < len(row) else ""
                row[i] = next(c for c in "abc" if c != a and c != b)
        return "".join(row)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

边界只有一个真实邻居。连续问号逐个确定即可，题设保证原有相邻固定字符不冲突。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
