# 738. 单调递增的数字

[力扣中国站原题](https://leetcode.cn/problems/monotone-increasing-digits/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/monotone-increasing-digits/submissions/764155970/)已核对 308/308 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 36.60%。 [查看同语言对比](../../官方判题.md)

求不超过 n 的最大数，要求从左向右数位非递减。

## 逆向处理下降位并把后缀补九

从右往左发现相邻下降时，将左侧数位减一，记下以后可以全部放九的后缀起点。继续向左处理借位造成的新下降。

## 为什么成立

出现下降后保留左侧原前缀不可能满足限制，只能降低这一位或更高位。先只减一保留最大的可行前缀，前缀减小后用九填满后缀既合法又最大。

## Python 3 实现

```python
class Solution:
    def monotoneIncreasingDigits(self, n):
        digits = list(str(n))
        start = len(digits)
        for i in range(len(digits) - 1, 0, -1):
            if digits[i] < digits[i - 1]:
                digits[i - 1] = str(int(digits[i - 1]) - 1)
                start = i
        for i in range(start, len(digits)):
            digits[i] = "9"
        return int("".join(digits))
```

时间为 O(d)，d 为十进制位数，辅助空间为 O(d)。

## 边界与验证

连续相同数位可能一起向左传递调整。首位降到零后转为整数即可去掉前导零。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
