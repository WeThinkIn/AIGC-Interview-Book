# 925. 长按键入

[力扣中国站原题](https://leetcode.cn/problems/long-pressed-name/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

判断输入串是否可由原名中某些按键被长按产生。

## 优先匹配姓名中的下一个字符

每次能匹配原名的下一个字符就前进，否则要求当前字符等于刚刚输入的字符。最后检查原名是否全部读完。

## 为什么成立

长按只能增加某个连续段的长度。优先匹配本段所需的字符后，多出的相同字符可解释为长按，其他字符无法补救。

## Python 3 实现

```python
class Solution:
    def isLongPressedName(self, name, typed):
        i = 0
        for j, c in enumerate(typed):
            if i < len(name) and c == name[i]:
                i += 1
            elif j == 0 or c != typed[j - 1]:
                return False
        return i == len(name)
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

姓名中同一字母可以连续出现多次。输入串用尽后若还有姓名字符未匹配，答案为假。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
