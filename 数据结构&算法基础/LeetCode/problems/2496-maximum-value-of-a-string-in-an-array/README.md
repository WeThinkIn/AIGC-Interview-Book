# 2496. 数组中字符串的最大值

[力扣中国站原题](https://leetcode.cn/problems/maximum-value-of-a-string-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

若一个字符串全为数字，则取它表示的十进制整数，否则取它的长度，求所有字符串值中的最大值。

## 按字符类别选择数值或长度

逐项使用数字字符检查满足条件的字符串，按对应规则求值，以生成器交给最大值运算。

## 为什么成立

全为数字和至少含一个字母是互斥且完备的两种情况，每个字符串都能唯一落入一个分支。取所有转换结果中的最大值就是题目所求。

## Python 3 实现

```python
class Solution:
    def maximumValue(self, strs):
        return max(int(s) if s.isdigit() else len(s) for s in strs)
```

时间为 O(L)，L 为所有字符串总长，辅助空间为 O(1)，按题面数值范围。

## 边界与验证

纯数字串的前导零不贡献数值，混合字母和数字的字符串则每个字符都计入长度。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
