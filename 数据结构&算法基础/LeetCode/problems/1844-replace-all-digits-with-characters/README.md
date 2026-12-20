# 1844. 将所有数字用字符替换

[力扣中国站原题](https://leetcode.cn/problems/replace-all-digits-with-characters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

将字符串奇数下标处的数字换成前一个字母向后移动指定步数所得的字母。

## 用前一个字母的编码加偏移量

按步长二访问数字位置，取前一个小写字母的编码，加上数字值，再转回字符。

## 为什么成立

小写英文字母的编码连续，向后移动一步就对应编码增加一。每次读取的前一位都是原字母，更新彼此独立。

## Python 3 实现

```python
class Solution:
    def replaceDigits(self, s):
        out = list(s)
        for i in range(1, len(s), 2):
            out[i] = chr(ord(s[i - 1]) + int(s[i]))
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(n)，含构造结果。

## 边界与验证

数字零表示原字母不变。题目保证移动后不超过 z。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
