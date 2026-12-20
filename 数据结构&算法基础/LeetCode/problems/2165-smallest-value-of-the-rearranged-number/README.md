# 2165. 重排数字的最小值

[力扣中国站原题](https://leetcode.cn/problems/smallest-value-of-the-rearranged-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

重排整数的数位，保持符号且不允许前导零，求可以得到的最小整数。

## 按正负号决定数位排序方向

负数让绝对值尽量大，按降序排。正数先升序排，再将最小非零数字与首位交换。

## 为什么成立

等长非负十进制数的大小由首个不同位决定。正数首位必须尽可能小且非零，交换后余下的零仍集中在前面，后缀保持升序。负数的比较方向反转。

## Python 3 实现

```python
class Solution:
    def smallestNumber(self, num):
        if not num:
            return 0
        digits = sorted(str(abs(num)), reverse=num < 0)
        if num < 0:
            return -int("".join(digits))
        i = 0
        while digits[i] == "0":
            i += 1
        digits[0], digits[i] = digits[i], digits[0]
        return int("".join(digits))
```

时间为 O(d log d)，d 为数位数，辅助空间为 O(d)。

## 边界与验证

零单独返回。重复数位和末尾的零都要保留。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
