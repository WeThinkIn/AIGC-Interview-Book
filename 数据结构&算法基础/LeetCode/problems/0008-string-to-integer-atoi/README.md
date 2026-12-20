# 8. 字符串转换整数 (atoi)

[力扣中国站原题](https://leetcode.cn/problems/string-to-integer-atoi/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/string-to-integer-atoi/submissions/764040998/)已核对 1096/1096 个用例。运行时间 1 ms，击败 **56.11%**，内存 18.9 MB，击败 99.81%。 [查看同语言对比](../../官方判题.md)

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

## 对照实现 · 截取至多十一位有效数字

去掉开头的空格、至多一个符号和连续前导零。手动遍历接下来的至多十一位数字，按十进制逐位累加，一遇到非数字就停止。

任意十一位且首位非零的数都超过正负两个界限。更长的前缀截成十一位后，饱和结果不变。零或缺少有效数字都返回零。

时间为 O(n)，辅助空间为 O(n)，字符串切片及去除前缀会生成副本。先去掉前导零再限长。负数的绝对值上限比正数多一。

```python
class Solution:
    def myAtoi(self, s):
        s = s.lstrip(" ")
        negative = s.startswith("-")
        if s.startswith(("-", "+")):
            s = s[1:]
        s = s.lstrip("0")
        value = 0
        for ch in s[:11]:
            if not "0" <= ch <= "9":
                break
            value = value * 10 + ord(ch) - 48
        if negative:
            return -min(value, 2147483648)
        return min(value, 2147483647)
```

## 边界与验证

只处理第一个符号。输入 +-12 得到 0，输入 42.7 得到 42，负数一侧的绝对值上限比正数多 1。

本地通过 5 组公开输入和 112 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
