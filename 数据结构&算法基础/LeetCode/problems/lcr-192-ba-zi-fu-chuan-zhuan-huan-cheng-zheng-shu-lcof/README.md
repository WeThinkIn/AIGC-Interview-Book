# LCR 192. 把字符串转换成整数 (atoi)

[力扣中国站原题](https://leetcode.cn/problems/ba-zi-fu-chuan-zhuan-huan-cheng-zheng-shu-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

忽略开头的空格，读取一个可选符号和连续数字，将结果截到有符号 32 位整数范围。

## 只消费合法数字前缀

游标只向前移动。每次追加十进制数字前，比较当前数与边界去掉末位后的值。已确定越界时可以直接返回边界。

## 为什么成立

追加数字只会增大绝对值或保持为零，因此越界不能靠后续数字消除。数字循环在首个非数字字符前结束，后面的文本无法改变结果。

## Python 3 实现

```python
class Solution:
    def myAtoi(self, s: str) -> int:
        n, i = len(s), 0
        while i < n and s[i] == " ":
            i += 1
        negative = i < n and s[i] == "-"
        if i < n and s[i] in "+-":
            i += 1
        result = 0
        last = 8 if negative else 7
        while i < n and "0" <= s[i] <= "9":
            digit = ord(s[i]) - 48
            if result > 214748364 or (result == 214748364 and digit > last):
                return -2147483648 if negative else 2147483647
            result = result * 10 + digit
            i += 1
        return -result if negative else result
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只处理第一个符号。输入 +-12 得到 0，输入 42.7 得到 42，负数一侧的绝对值上限比正数多 1。

本地通过 3 组公开输入和 77 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
