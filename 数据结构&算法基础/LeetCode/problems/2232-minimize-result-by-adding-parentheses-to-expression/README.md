# 2232. 向表达式添加括号后的最小结果

[力扣中国站原题](https://leetcode.cn/problems/minimize-result-by-adding-parentheses-to-expression/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

给两个正整数的加法表达式加一对跨过加号的括号，使隐式乘法计算出的值最小。

## 枚举加号两边的括号位置

枚举左数后缀和右数前缀作为括号内的两个加数。把外侧非空部分当作乘数，计算结果并记录最小值对应的字符串。

## 为什么成立

合法左括号必在左数某个数字前，右括号必在右数某个数字后，因此枚举的切分与所有合法表达式一一对应。比较所有数值即可取得最小者。

## Python 3 实现

```python
class Solution:
    def minimizeResult(self, expression):
        a, b = expression.split("+")
        best = float("inf")
        for i in range(len(a)):
            left = int(a[:i] or 1)
            x = int(a[i:])
            for j in range(1, len(b) + 1):
                value = left * (x + int(b[:j])) * int(b[j:] or 1)
                if value < best:
                    best = value
                    ans = a[:i] + "(" + a[i:] + "+" + b[:j] + ")" + b[j:]
        return ans
```

时间为 O(n³)，含每次切片与解析开销，辅助空间为 O(n)。

## 边界与验证

括号外面没有数字时乘数为一。括号内加号的两侧都必须至少保留一位。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
