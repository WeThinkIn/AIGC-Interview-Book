# 13. 罗马数字转整数

[力扣中国站原题](https://leetcode.cn/problems/roman-to-integer/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/roman-to-integer/submissions/764033294/)已核对 3999/3999 个用例。运行时间 4 ms，击败 **72.21%**，内存 19.2 MB，击败 14.07%。 [查看同语言对比](../../官方判题.md)

把一个合法的罗马数字还原为十进制整数。

## 逆向扫描识别减法对

从右往左读，保存右侧紧邻符号的数值。当前值小于它时做减法，其余情况做加法。

## 为什么成立

在合法表示中，只有减法组合的第一项比右邻居小。给每个符号确定一次正负号再求和，恰好得到原数。

## Python 3 实现

```python
class Solution:
    def romanToInt(self, s: str) -> int:
        values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
        total = previous = 0
        for symbol in reversed(s):
            value = values[symbol]
            total += -value if value < previous else value
            previous = value
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

输入保证合法。若要检查任意字符串是否遵循罗马数字规则，还需检查连续重复和允许的减法组合。

本地通过 3 组公开输入和 3999 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
