# 168. Excel 表列名称

[力扣中国站原题](https://leetcode.cn/problems/excel-sheet-column-title/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/excel-sheet-column-title/submissions/764038912/)已核对 22/22 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 39.82%。 [查看同语言对比](../../官方判题.md)

将正整数列号转换为由大写字母构成的表格列名。

## 每轮先减一再取余

每轮先减一，将一到二十六平移到零到二十五，再用余数确定最低位字母，商作为剩余前缀继续转换。

## 为什么成立

列号恰可写成 26 乘以前缀值再加末位字母的一基编号。减一后的商与余数就唯一给出了这两部分。

## Python 3 实现

```python
class Solution:
    def convertToTitle(self, columnNumber):
        out = []
        while columnNumber:
            columnNumber, d = divmod(columnNumber - 1, 26)
            out.append(chr(65 + d))
        return "".join(reversed(out))
```

时间为 O(log₂₆ n)，辅助空间为 O(log₂₆ n)。

## 边界与验证

26 应当输出 Z。最后要反转由低位到高位收集的字符。

本地通过 3 组公开输入和 107 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
