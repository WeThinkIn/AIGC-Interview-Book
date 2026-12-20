# 29. 两数相除

[力扣中国站原题](https://leetcode.cn/problems/divide-two-integers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/divide-two-integers/submissions/764033685/)已核对 994/994 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 97.40%。 [查看同语言对比](../../官方判题.md)

不使用乘法、除法和取余，得到向零截断的 32 位有符号商。

## 在负数域中倍增，再逐位扣减

先把两个数都转成非正值。通过加法把除数和对应的商一起倍增，找到可以扣掉的最大块。再从高位向低位检查，能扣就把当前块记入商。

## 为什么成立

每轮开始时余数绝对值小于当前块的两倍，因此当前位最多使用一次。处理完最小块后，余数绝对值小于除数绝对值，恢复符号即为向零截断。

## Python 3 实现

```python
class Solution:
    def divide(self, dividend: int, divisor: int) -> int:
        if dividend == -2147483648 and divisor == -1:
            return 2147483647
        negative = (dividend < 0) != (divisor < 0)
        a = dividend if dividend < 0 else -dividend
        b = divisor if divisor < 0 else -divisor
        if a > b:
            return 0
        step, add = b, -1
        while step >= -1073741824 and step + step >= a:
            step += step
            add += add
        quotient = 0
        while True:
            if step >= a:
                a -= step
                quotient += add
            if add == -1:
                break
            step >>= 1
            add >>= 1
        return quotient if negative else -quotient
```

时间为 O(1 + log(|商|+1))，辅助空间为 O(1)。

## 边界与验证

最小整数除以 −1 必须饱和到 2147483647。倍增之前先比较半个负边界，避免在判断表达式里就发生溢出。

本地通过 2 组公开输入和 148 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
