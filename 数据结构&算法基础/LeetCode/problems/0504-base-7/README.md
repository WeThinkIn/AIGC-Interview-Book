# 504. 七进制数

[力扣中国站原题](https://leetcode.cn/problems/base-7/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/base-7/submissions/764052800/)已核对 241/241 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 96.36%。 [查看同语言对比](../../官方判题.md)

将十进制整数输出为七进制字符串。

## 反复除七取余

处理绝对值，每次取出最低位并将商作为下一轮输入。最后一起翻转所有数位和可选负号。

## 为什么成立

每一步都满足原数等于商乘七加余数，所以余数依次给出从低到高的七进制位。

## Python 3 实现

```python
class Solution:
    def convertToBase7(self, num):
        if not num:
            return "0"
        x = abs(num)
        out = []
        while x:
            x, digit = divmod(x, 7)
            out.append(str(digit))
        if num < 0:
            out.append("-")
        return "".join(reversed(out))
```

时间为 O(log(|num|+2))，辅助空间为 O(log(|num|+2))。

## 边界与验证

零不会进入循环，须单独返回。处理绝对值也避免负数整除向下取整的问题。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
