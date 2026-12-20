# 1957. 删除字符使字符串变好

[力扣中国站原题](https://leetcode.cn/problems/delete-characters-to-make-fancy-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

删除尽量少的字符，使结果中不会出现连续三个相同字符。

## 每个连续相同字符段最多留下两个

依次扫描字符。若新字符会与已保留的末尾两个字符构成三连，就舍弃它，其他情况都追加。

## 为什么成立

每段连续相同字符最多能保留两个，否则一定出现三连。当前做法保留每段允许的最大数量，也没有删空任何一段，不会使相隔两段的同类字符相接。

## Python 3 实现

```python
class Solution:
    def makeFancyString(self, s):
        out = []
        for ch in s:
            if len(out) < 2 or not (out[-1] == out[-2] == ch):
                out.append(ch)
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

判断应以保留结果末尾为准。长度不足二时直接保留。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
