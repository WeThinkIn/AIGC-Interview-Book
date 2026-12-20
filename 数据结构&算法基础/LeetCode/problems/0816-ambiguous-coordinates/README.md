# 816. 模糊坐标

[力扣中国站原题](https://leetcode.cn/problems/ambiguous-coordinates/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

恢复删去逗号和小数点的坐标，列出所有没有多余零的可能表示。

## 分开枚举逗号和合法小数点

枚举左右数字之间的切分位置，然后对每一侧分别考虑整数与各个可能的小数点位置，最后组合输出。

## 为什么成立

整数部分只有单独一个零时可以零开头，小数部分末尾不能是零。过滤这两条规则后，每一对表示都能还原输入，且不同切分不可能给出同一坐标字符串。

## Python 3 实现

```python
class Solution:
    def ambiguousCoordinates(self, s):
        def forms(t):
            if len(t) == 1 or t[0] != "0":
                yield t
            if t[-1] != "0":
                for i in range(1, len(t)):
                    yield t[:i] + "." + t[i:]
                    if t[0] == "0":
                        break

        s = s[1:-1]
        ans = []
        for k in range(1, len(s)):
            left = list(forms(s[:k]))
            right = list(forms(s[k:]))
            ans.extend(f"({x}, {y})" for x in left for y in right)
        return ans
```

时间为 O(n⁴) 最坏，含输出字符，辅助空间为 O(n²)，不计输出。

## 边界与验证

小数点左右都至少有一个数字。输出逗号后保留一个空格。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 回溯 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
