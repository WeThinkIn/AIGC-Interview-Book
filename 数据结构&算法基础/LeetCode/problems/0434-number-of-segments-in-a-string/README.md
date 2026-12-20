# 434. 字符串中的单词数

[力扣中国站原题](https://leetcode.cn/problems/number-of-segments-in-a-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/number-of-segments-in-a-string/submissions/764049291/)已核对 28/28 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 67.87%。 [查看同语言对比](../../官方判题.md)

统计字符串中由连续非空格字符组成的单词段数。

## 数每段非空白字符的开头

只在当前字符不是空格、且它位于开头或前一个字符为空格时累加。

## 为什么成立

每个非空格连续段都有且只有一个开始位置，这个条件正好识别所有这样的下标。

## Python 3 实现

```python
class Solution:
    def countSegments(self, s):
        count = 0
        for i, c in enumerate(s):
            if c != " " and (i == 0 or s[i - 1] == " "):
                count += 1
        return count
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

标点也属于非空格字符。连续空格和末尾空格不会产生多余段。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
