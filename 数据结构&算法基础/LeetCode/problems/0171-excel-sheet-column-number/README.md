# 171. Excel 表列序号

[力扣中国站原题](https://leetcode.cn/problems/excel-sheet-column-number/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/excel-sheet-column-number/submissions/764041930/)已核对 1002/1002 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 10.38%。 [查看同语言对比](../../官方判题.md)

将由大写字母构成的表格列名还原为正整数列号。

## 从左向右累加列名的位权

每读取一个字母，前缀值乘以 26，再加上当前字母在字母表中的一基编号。

## 为什么成立

已读前缀增加一位时，每个原有字母的位权都放大 26 倍。新添的个位贡献就是该字母编号。

## Python 3 实现

```python
class Solution:
    def titleToNumber(self, columnTitle):
        ans = 0
        for c in columnTitle:
            ans = ans * 26 + ord(c) - 64
        return ans
```

时间为 O(L)，L 为列名长度，辅助空间为 O(1)。

## 对照实现 · 按 ASCII 字节累积列号

先把列名转为 ASCII 字节序列，遍历时直接得到整数，减去 64 就是当前位的值。

已读前缀的每个位权在追加字符后都扩大 26 倍，再加上新字母对应的 1 到 26，归纳可得完整列号。

时间为 O(n)，辅助空间为 O(n)。Z 对应 26，不能按普通的零起点数位处理。编码会分配一份字节副本。

```python
class Solution:
    def titleToNumber(self, columnTitle):
        ans = 0
        for value in columnTitle.encode("ascii"):
            ans = 26 * ans + (value - 64)
        return ans
```

## 边界与验证

A 代表 1，Z 代表 26，所以 AA 对应 27。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
