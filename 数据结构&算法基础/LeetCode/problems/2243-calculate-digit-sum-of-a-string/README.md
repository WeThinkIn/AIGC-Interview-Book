# 2243. 计算字符串的数字和

[力扣中国站原题](https://leetcode.cn/problems/calculate-digit-sum-of-a-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

数字串每轮按固定长度切组，再用每组数字之和的十进制表示拼成新串，求停止时的结果。

## 分组求数位和直到长度达标

当字符串长度超过 k 时，逐段求和并转成字符串，按段的先后顺序连接，整轮完成后统一替换原串。

## 为什么成立

每轮的各组都以该轮开始时的字符串为准，切片按顺序恰好覆盖所有数字。同步拼接后就得到了规则指定的下一轮输入，循环终止时长度满足要求。

## Python 3 实现

```python
class Solution:
    def digitSum(self, s, k):
        while len(s) > k:
            s = "".join(str(sum(map(int, s[i : i + k]))) for i in range(0, len(s), k))
        return s
```

时间为 O(各轮处理的字符总数)，辅助空间为 O(n)。

## 边界与验证

末组可以不足 k 位。全零分组需要保留一个零，求和结果也可能占多位。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
