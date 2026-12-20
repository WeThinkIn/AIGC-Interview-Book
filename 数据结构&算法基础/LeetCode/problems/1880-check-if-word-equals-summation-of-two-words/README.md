# 1880. 检查某单词是否等于两单词之和

[力扣中国站原题](https://leetcode.cn/problems/check-if-word-equals-summation-of-two-words/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

字母 a 到 j 对应零到九，判断前两个单词所表示数的和是否等于第三个。

## 把字母编码按十进制逐位累加

从左向右读取字符，当前数值乘十后加上该字母与 a 的编码差。转换三个单词后检查加法关系。

## 为什么成立

每次乘十恰好给末位腾出一位，再加数字就得到更长前缀对应的数值。按此递推能准确解释整个单词。

## Python 3 实现

```python
class Solution:
    def isSumEqual(self, firstWord, secondWord, targetWord):
        def value(s):
            v = 0
            for c in s:
                v = 10 * v + ord(c) - 97
            return v

        return value(firstWord) + value(secondWord) == value(targetWord)
```

时间为 O(L)，L 为三串总长度，辅助空间为 O(1)。

## 边界与验证

单词开头的 a 等价于前导零，不影响数值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
