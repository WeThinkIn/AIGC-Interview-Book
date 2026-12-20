# LCR 164. 破解闯关密码

[力扣中国站原题](https://leetcode.cn/problems/ba-shu-zu-pai-cheng-zui-xiao-de-shu-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

把所有非负整数拼成字典序最小的数字串，允许保留前导零。

## 比较两段数字不同拼接顺序下的字典序

对两段数字串 a 和 b，比较 ab 与 ba 的大小，将产生较小拼接的那个排在前面。用此比较规则排序，再依次连接全部字符串。

## 为什么成立

相邻两项交换只改变这两个相邻片段，同长度数字串的大小由字典序决定。该比较等价于比较两段字符串无限重复后的序列，具有传递性。不断消除相邻逆序不会使答案变大。d 是最长数字串长度。

## Python 3 实现

```python
from functools import cmp_to_key


class Solution:
    def crackPassword(self, password):
        def compare(a, b):
            x, y = a + b, b + a
            return (x > y) - (x < y)

        return "".join(sorted(map(str, password), key=cmp_to_key(compare)))
```

时间为 O(n log n·d)，辅助空间为 O(nd)。

## 边界与验证

不能直接按整数大小或单独的字符串字典序排序。例如 30 应出现在 3 之前。全部为零时也保留每个零。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
