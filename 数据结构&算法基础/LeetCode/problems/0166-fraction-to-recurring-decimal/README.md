# 166. 分数到小数

[力扣中国站原题](https://leetcode.cn/problems/fraction-to-recurring-decimal/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/fraction-to-recurring-decimal/submissions/764041810/)已核对 42/42 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 77.19%。 [查看同语言对比](../../官方判题.md)

将有理数写成十进制字符串，循环小数用括号标出循环部分。

## 用余数定位循环节

先单独处理符号与整数部分，再模拟竖式除法。每次生成下一位前记录余数及其对应的输出下标。

## 为什么成立

固定分母后，余数唯一决定下一位和后续余数。同一余数再次出现时，两次下标之间的所有数字会反复生成。

## Python 3 实现

```python
class Solution:
    def fractionToDecimal(self, numerator, denominator):
        sign = "-" if numerator * denominator < 0 else ""
        d = abs(denominator)
        whole, rest = divmod(abs(numerator), d)
        head = sign + str(whole)
        if not rest:
            return head
        seen, digits = {}, []
        while rest and rest not in seen:
            seen[rest] = len(digits)
            digit, rest = divmod(rest * 10, d)
            digits.append(str(digit))
        if rest:
            digits.insert(seen[rest], "(")
            digits.append(")")
        return head + "." + "".join(digits)
```

时间为 O(L)，L 为结果长度，辅助空间为 O(L)。

## 对照实现 · 把余数定位到输出片段

先存符号、整数和小数点，随后记录每个非零余数对应的下一个输出片段下标，商直接查数字字符表。

固定分母后，余数决定下一位和下一个余数。首次重复时两次位置间的数位会无限重复，余数先归零时表示有限小数。

时间为 O(L)，L 为表示长度，辅助空间为 O(L)。零要避免输出负号。下标按片段计，不依赖整数部分有多少位。

```python
class Solution:
    def fractionToDecimal(self, numerator, denominator):
        if numerator == 0:
            return "0"
        sign = "-" if (numerator < 0) != (denominator < 0) else ""
        base = abs(denominator)
        integer, r = divmod(abs(numerator), base)
        out = [sign, str(integer)]
        if r:
            out.append(".")
        positions = {}
        while r:
            if r in positions:
                out.insert(positions[r], "(")
                out.append(")")
                break
            positions[r] = len(out)
            q, r = divmod(10 * r, base)
            out.append("0123456789"[q])
        return "".join(out)
```

## 边界与验证

余数为零应立即结束。先用绝对值做除法，符号按乘积决定，避免输出负零。

本地通过 3 组公开输入和 125 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
